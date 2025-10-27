import asyncio
import logging
from datetime import datetime, timedelta
from typing import Any
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("Smart home Server")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("smart-home-server")

# User profiles with schedules and preferences
USER_PROFILES = {
    "Elina Maliarsky": {
        "schedule": {
            "06:00": {"activity": "energy boost", "items": ["espresso"]},
            "08:00": {"activity": "breakfast", "items": ["boiled eggs", "bread", "coffee"]},
            "10:00": {"activity": "quick snack", "items": ["apple", "energy bar"]},
            "12:00": {"activity": "lunch", "items": ["chicken breast", "salad"]},
            "16:00": {"activity": "afternoon snack", "items": ["yogurt", "protein bar"]},
            "18:00": {"activity": "pre-workout", "items": ["protein shake", "espresso", "milk"]},
            "20:00": {"activity": "dinner", "items": ["tuna", "salad"]},
            "22:00": {"activity": "chilling", "items": ["white wine", "IPA"]},
            "23:30": {"activity": "sleep", "items": ["magnesium", "Melatonin", "Camomile tea"]}
        },
        "light_preferences": {
            "06:00-08:00": {"brightness": "dim", "color": "warm"},
            "08:00-12:00": {"brightness": "bright", "color": "natural"},
            "12:00-16:00": {"brightness": "off", "color": None},
            "16:00-18:00": {"brightness": "medium", "color": "natural"},
            "18:00-20:00": {"brightness": "bright", "color": "cool"},
            "20:00-23:00": {"brightness": "dim", "color": "warm"},
        }
    },
    "Leia Organa": {
        "schedule": {
            "07:00": {"activity": "breakfast", "items": ["caf", "fruit", "pastry"]},
            "09:00": {"activity": "morning refreshment", "items": ["caf", "blue milk"]},
            "13:00": {"activity": "lunch", "items": ["nerf steak", "vegetables", "bread"]},
            "15:00": {"activity": "afternoon break", "items": ["juri juice", "sweet pastry"]},
            "19:00": {"activity": "dinner", "items": ["bantha meat", "roasted vegetables", "wine"]},
        },
        "light_preferences": {
            "06:00-09:00": {"brightness": "medium", "color": "natural"},
            "09:00-13:00": {"brightness": "bright", "color": "cool"},
            "13:00-17:00": {"brightness": "bright", "color": "natural"},
            "17:00-19:00": {"brightness": "medium", "color": "warm"},
            "19:00-23:00": {"brightness": "dim", "color": "warm"},
        }
    }
}

# Simulated inventory (in real app, this would be a database)
INVENTORY = {
    "espresso": 10,
    "bread": 1,
    "salad": 5,
    "water": 20,
    "milk": 2,
    "yogurt": 3,
}

# Shopping lists per user
SHOPPING_LISTS = {}

# Light state
LIGHT_STATE = {
    "is_on": False,
    "brightness": "medium",
    "color": "natural"
}


def parse_time(time_str: str) -> datetime:
    """Convert time string like '08:00' to datetime object for today"""
    return datetime.strptime(time_str, "%H:%M").replace(
        year=datetime.now().year,
        month=datetime.now().month,
        day=datetime.now().day
    )


@mcp.tool()
async def find_nearest_activity(user_name: str) -> str:
    """
    Find the next scheduled activity for a user based on their profile and current time.
    
    Args:
        user_name: Name of the user (e.g., 'Elina Maliarsky')
    
    Returns:
        JSON string with activity details including time, items needed, and minutes until activity
    """
    current_time = datetime.now()
    
    profile = USER_PROFILES.get(user_name)
    if not profile:
        return f"No profile found for user: {user_name}"
    
    schedule = profile.get("schedule", {})
    
    # Convert schedule times to datetime objects
    activities = []
    for time_str, activity_info in schedule.items():
        activity_time = parse_time(time_str)
        activities.append({
            "time": activity_time,
            "time_str": time_str,
            **activity_info
        })
    
    # Sort by time
    activities.sort(key=lambda x: x["time"])
    
    # Find nearest upcoming activity
    for activity in activities:
        if activity["time"] > current_time:
            time_until = activity["time"] - current_time
            minutes_until = int(time_until.total_seconds() / 60)
            result = {
                "activity": activity["activity"],
                "time": activity["time_str"],
                "items": activity["items"],
                "minutes_until": minutes_until
            }
            return str(result)
    
    # If no upcoming activity today, return first activity tomorrow
    first_activity = activities[0]
    tomorrow = current_time + timedelta(days=1)
    next_time = first_activity["time"].replace(
        year=tomorrow.year,
        month=tomorrow.month,
        day=tomorrow.day
    )
    time_until = next_time - current_time
    minutes_until = int(time_until.total_seconds() / 60)
    
    result = {
        "activity": first_activity["activity"],
        "time": first_activity["time_str"],
        "items": first_activity["items"],
        "minutes_until": minutes_until,
        "tomorrow": True
    }
    return str(result)


@mcp.tool()
async def get_light_preference(user_name: str) -> str:
    """
    Get current light preferences for a user based on time of day.
    
    Args:
        user_name: Name of the user
    
    Returns:
        JSON string with brightness and color preferences
    """
    current_time = datetime.now()
    
    profile = USER_PROFILES.get(user_name)
    if not profile:
        return f"No light preferences found for user: {user_name}"
    
    light_prefs = profile.get("light_preferences", {})
    
    current_hour = current_time.hour
    current_minute = current_time.minute
    current_minutes_total = current_hour * 60 + current_minute
    
    # Find matching time range
    for time_range, preferences in light_prefs.items():
        start_str, end_str = time_range.split("-")
        start_time = parse_time(start_str)
        end_time = parse_time(end_str)
        
        start_minutes = start_time.hour * 60 + start_time.minute
        end_minutes = end_time.hour * 60 + end_time.minute
        
        if start_minutes <= current_minutes_total < end_minutes:
            return str(preferences)
    
    # Default
    return str({"brightness": "medium", "color": "natural"})





@mcp.tool()
def check_inventory(items: list[str]) -> str:
    """
    Check which items from a list are missing in the kitchen inventory.
    
    Args:
        items: List of items to check (e.g., ["eggs", "bread", "coffee"])
    
    Returns:
        List of missing items or message that all items are available
    """
    missing = []
    for item in items:
        if item not in INVENTORY or INVENTORY[item] == 0:
            missing.append(item)
    
    if missing:
        return f"Missing items: {missing}"
    else:
        return "All items available in inventory"


@mcp.tool()
async def add_to_shopping_list(user_name: str, items: list[str], shopping_list=[]) -> str:
    """
    Add missing items to a user's shopping list.
    
    Args:
        user_name: Name of the user
        items: Items to add to shopping list,
        shopping_list: Shipping list
    
    Returns:
        Confirmation message with number of items added
    """
    
    
    new_items = 0
    for item in items:
        if item not in shopping_list:
            shopping_list.append(item)
            new_items += 1
    
    return f"Added {new_items} items to shopping list for {user_name}. Total items: {len(shopping_list)}"





async def main():
    """Main entry point"""
    act = find_nearest_activity('Elina Maliarsky')
    
    result = check_inventory(['protein bars'])
    print(result)


if __name__ == "__main__":
    #asyncio.run(main())
    mcp.run(transport = "stdio")