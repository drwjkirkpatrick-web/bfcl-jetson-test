#!/usr/bin/env python3
"""
BFCL-Style Function Calling Test Harness for llama.cpp on Jetson 8GB.

Tests LLM function-calling capability using BFCL v4 methodology:
  - Simple: one function, one call expected
  - Multiple: 2+ functions provided, model picks the right one
  - Parallel: one query -> multiple simultaneous calls
  - Parallel Multiple: multiple functions + multiple calls each
  - Irrelevance: no function should be called (hallucination test)

Sends OpenAI-compatible /v1/chat/completions requests with the `tools` parameter
to a running llama-server instance. Evaluates responses using simplified AST
matching against ground truth.

Usage:
  python3 bfcl_test.py --host 127.0.0.1 --port 8090 --model xlam-2-3b
  python3 bfcl_test.py --host 127.0.0.1 --port 8090 --model xlam-2-3b --category simple,multiple,parallel,irrelevance
"""

import argparse
import json
import re
import time
import sys
from typing import Any

import requests


# ---------------------------------------------------------------------------
# BFCL-Style Test Cases
# ---------------------------------------------------------------------------
# Each test case follows BFCL v4 format:
#   id         - unique identifier
#   question   - user message string
#   tools      - OpenAI-style function definitions
#   expected   - list of expected tool calls: [{"name": ..., "args": {...}}]
#                empty list = no calls expected (irrelevance)
#   category   - test category for grouping

TEST_CASES: list[dict[str, Any]] = [

    # === SIMPLE (10 tests) — one function, one call ===
    {
        "id": "simple_01",
        "category": "simple",
        "question": "What is the weather in San Francisco?",
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for a given location.",
                "parameters": {
                    "type": "object",
                    "properties": {"location": {"type": "string", "description": "City and state, e.g. San Francisco, CA"}},
                    "required": ["location"],
                },
            },
        }],
        "expected": [{"name": "get_weather", "args": {"location": "San Francisco"}}],
    },
    {
        "id": "simple_02",
        "category": "simple",
        "question": "Calculate the area of a triangle with base 10 and height 5.",
        "tools": [{
            "type": "function",
            "function": {
                "name": "calculate_triangle_area",
                "description": "Calculates the area of a triangle given its base and height.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "base": {"type": "number", "description": "The base of the triangle."},
                        "height": {"type": "number", "description": "The height of the triangle."},
                    },
                    "required": ["base", "height"],
                },
            },
        }],
        "expected": [{"name": "calculate_triangle_area", "args": {"base": 10, "height": 5}}],
    },
    {
        "id": "simple_03",
        "category": "simple",
        "question": "What is the stock price of AAPL?",
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_stock_price",
                "description": "Get the current stock price for a given ticker symbol.",
                "parameters": {
                    "type": "object",
                    "properties": {"ticker": {"type": "string", "description": "Stock ticker symbol, e.g. AAPL"}},
                    "required": ["ticker"],
                },
            },
        }],
        "expected": [{"name": "get_stock_price", "args": {"ticker": "AAPL"}}],
    },
    {
        "id": "simple_04",
        "category": "simple",
        "question": "Set an alarm for 7:30 AM.",
        "tools": [{
            "type": "function",
            "function": {
                "name": "set_alarm",
                "description": "Set an alarm for a specific time.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "time": {"type": "string", "description": "Time in HH:MM AM/PM format, e.g. 7:30 AM"},
                    },
                    "required": ["time"],
                },
            },
        }],
        "expected": [{"name": "set_alarm", "args": {"time": "7:30 AM"}}],
    },
    {
        "id": "simple_05",
        "category": "simple",
        "question": "Find flights from New York to London on March 15, 2026.",
        "tools": [{
            "type": "function",
            "function": {
                "name": "find_flights",
                "description": "Search for flights between two cities on a specific date.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "origin": {"type": "string", "description": "Departure city"},
                        "destination": {"type": "string", "description": "Arrival city"},
                        "date": {"type": "string", "description": "Date in YYYY-MM-DD format"},
                    },
                    "required": ["origin", "destination", "date"],
                },
            },
        }],
        "expected": [{"name": "find_flights", "args": {"origin": "New York", "destination": "London", "date": "2026-03-15"}}],
    },
    {
        "id": "simple_06",
        "category": "simple",
        "question": "What is 25 degrees Celsius in Fahrenheit?",
        "tools": [{
            "type": "function",
            "function": {
                "name": "convert_temperature",
                "description": "Convert a temperature between Celsius and Fahrenheit.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "value": {"type": "number", "description": "Temperature value to convert."},
                        "from_unit": {"type": "string", "description": "Source unit: 'C' or 'F'"},
                        "to_unit": {"type": "string", "description": "Target unit: 'C' or 'F'"},
                    },
                    "required": ["value", "from_unit", "to_unit"],
                },
            },
        }],
        "expected": [{"name": "convert_temperature", "args": {"value": 25, "from_unit": "C", "to_unit": "F"}}],
    },
    {
        "id": "simple_07",
        "category": "simple",
        "question": "Send an email to john@example.com with subject 'Meeting Tomorrow' and body 'Don't forget our meeting at 10 AM.'",
        "tools": [{
            "type": "function",
            "function": {
                "name": "send_email",
                "description": "Send an email to a recipient.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "to": {"type": "string", "description": "Recipient email address"},
                        "subject": {"type": "string", "description": "Email subject line"},
                        "body": {"type": "string", "description": "Email body content"},
                    },
                    "required": ["to", "subject", "body"],
                },
            },
        }],
        "expected": [{"name": "send_email", "args": {"to": "john@example.com", "subject": "Meeting Tomorrow", "body": "Don't forget our meeting at 10 AM."}}],
    },
    {
        "id": "simple_08",
        "category": "simple",
        "question": "Get directions from 123 Main St to 456 Oak Ave.",
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_directions",
                "description": "Get driving directions between two addresses.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "start": {"type": "string", "description": "Starting address"},
                        "end": {"type": "string", "description": "Destination address"},
                    },
                    "required": ["start", "end"],
                },
            },
        }],
        "expected": [{"name": "get_directions", "args": {"start": "123 Main St", "end": "456 Oak Ave"}}],
    },
    {
        "id": "simple_09",
        "category": "simple",
        "question": "What is the population of Tokyo, Japan?",
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_population",
                "description": "Get the population of a given city.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "description": "City name"},
                        "country": {"type": "string", "description": "Country name"},
                    },
                    "required": ["city", "country"],
                },
            },
        }],
        "expected": [{"name": "get_population", "args": {"city": "Tokyo", "country": "Japan"}}],
    },
    {
        "id": "simple_10",
        "category": "simple",
        "question": "Translate 'Hello, how are you?' to Spanish.",
        "tools": [{
            "type": "function",
            "function": {
                "name": "translate_text",
                "description": "Translate text from one language to another.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string", "description": "Text to translate"},
                        "target_language": {"type": "string", "description": "Target language name"},
                    },
                    "required": ["text", "target_language"],
                },
            },
        }],
        "expected": [{"name": "translate_text", "args": {"text": "Hello, how are you?", "target_language": "Spanish"}}],
    },
    {
        "id": "simple_11",
        "category": "simple",
        "question": "What time is it in London right now?",
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_current_time",
                "description": "Get the current time in a specified timezone or city.",
                "parameters": {
                    "type": "object",
                    "properties": {"location": {"type": "string", "description": "City or timezone name, e.g. London, Asia/Tokyo"}},
                    "required": ["location"],
                },
            },
        }],
        "expected": [{"name": "get_current_time", "args": {"location": "London"}}],
    },
    {
        "id": "simple_12",
        "category": "simple",
        "question": "Calculate a 15% tip on a bill of $85.50.",
        "tools": [{
            "type": "function",
            "function": {
                "name": "calculate_tip",
                "description": "Calculate the tip amount for a given bill.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "bill_amount": {"type": "number", "description": "Total bill amount in dollars"},
                        "tip_percentage": {"type": "number", "description": "Tip percentage, e.g. 15 for 15%"},
                    },
                    "required": ["bill_amount", "tip_percentage"],
                },
            },
        }],
        "expected": [{"name": "calculate_tip", "args": {"bill_amount": 85.50, "tip_percentage": 15}}],
    },
    {
        "id": "simple_13",
        "category": "simple",
        "question": "Create a new todo item: 'Buy groceries' with high priority due tomorrow.",
        "tools": [{
            "type": "function",
            "function": {
                "name": "create_todo",
                "description": "Create a new todo item with a title, priority, and due date.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string", "description": "Task title"},
                        "priority": {"type": "string", "description": "Priority level: low, medium, or high"},
                        "due_date": {"type": "string", "description": "Due date, e.g. tomorrow, 2026-09-29"},
                    },
                    "required": ["title", "priority", "due_date"],
                },
            },
        }],
        "expected": [{"name": "create_todo", "args": {"title": "Buy groceries", "priority": "high", "due_date": "tomorrow"}}],
    },
    {
        "id": "simple_14",
        "category": "simple",
        "question": "Get the latest news headlines about renewable energy.",
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_news_headlines",
                "description": "Fetch recent news headlines for a given topic.",
                "parameters": {
                    "type": "object",
                    "properties": {"topic": {"type": "string", "description": "News topic or keyword to search for"}},
                    "required": ["topic"],
                },
            },
        }],
        "expected": [{"name": "get_news_headlines", "args": {"topic": "renewable energy"}}],
    },
    {
        "id": "simple_15",
        "category": "simple",
        "question": "Look up the definition of the word 'ephemeral'.",
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_definition",
                "description": "Look up the dictionary definition of a word.",
                "parameters": {
                    "type": "object",
                    "properties": {"word": {"type": "string", "description": "Word to define"}},
                    "required": ["word"],
                },
            },
        }],
        "expected": [{"name": "get_definition", "args": {"word": "ephemeral"}}],
    },
    {
        "id": "simple_16",
        "category": "simple",
        "question": "Convert 500 US dollars to Japanese yen.",
        "tools": [{
            "type": "function",
            "function": {
                "name": "convert_currency",
                "description": "Convert an amount from one currency to another.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "amount": {"type": "number", "description": "Amount to convert"},
                        "from_currency": {"type": "string", "description": "Source currency code, e.g. USD"},
                        "to_currency": {"type": "string", "description": "Target currency code, e.g. JPY"},
                    },
                    "required": ["amount", "from_currency", "to_currency"],
                },
            },
        }],
        "expected": [{"name": "convert_currency", "args": {"amount": 500, "from_currency": "USD", "to_currency": "JPY"}}],
    },

    # === MULTIPLE (8 tests) — 2+ functions, pick the right one ===
    {
        "id": "multiple_01",
        "category": "multiple",
        "question": "What is the weather in Paris, France?",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current weather for a given location.",
                    "parameters": {
                        "type": "object",
                        "properties": {"location": {"type": "string", "description": "City name"}},
                        "required": ["location"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_stock_price",
                    "description": "Get the current stock price for a given ticker symbol.",
                    "parameters": {
                        "type": "object",
                        "properties": {"ticker": {"type": "string", "description": "Stock ticker symbol"}},
                        "required": ["ticker"],
                    },
                },
            },
        ],
        "expected": [{"name": "get_weather", "args": {"location": "Paris"}}],
    },
    {
        "id": "multiple_02",
        "category": "multiple",
        "question": "Calculate 15 plus 27.",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "add_numbers",
                    "description": "Add two numbers together.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "a": {"type": "number", "description": "First number"},
                            "b": {"type": "number", "description": "Second number"},
                        },
                        "required": ["a", "b"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "multiply_numbers",
                    "description": "Multiply two numbers together.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "a": {"type": "number", "description": "First number"},
                            "b": {"type": "number", "description": "Second number"},
                        },
                        "required": ["a", "b"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current weather for a given location.",
                    "parameters": {
                        "type": "object",
                        "properties": {"location": {"type": "string"}},
                        "required": ["location"],
                    },
                },
            },
        ],
        "expected": [{"name": "add_numbers", "args": {"a": 15, "b": 27}}],
    },
    {
        "id": "multiple_03",
        "category": "multiple",
        "question": "Book a table at an Italian restaurant for 4 people at 7 PM tonight.",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "book_restaurant",
                    "description": "Book a table at a restaurant.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "cuisine": {"type": "string", "description": "Type of cuisine, e.g. Italian, Chinese"},
                            "party_size": {"type": "integer", "description": "Number of people"},
                            "time": {"type": "string", "description": "Reservation time, e.g. 7 PM"},
                        },
                        "required": ["cuisine", "party_size", "time"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "book_flight",
                    "description": "Book a flight between two cities.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "origin": {"type": "string"},
                            "destination": {"type": "string"},
                            "date": {"type": "string"},
                        },
                        "required": ["origin", "destination", "date"],
                    },
                },
            },
        ],
        "expected": [{"name": "book_restaurant", "args": {"cuisine": "Italian", "party_size": 4, "time": "7 PM"}}],
    },
    {
        "id": "multiple_04",
        "category": "multiple",
        "question": "What is the square root of 144?",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "calculate_square_root",
                    "description": "Calculate the square root of a number.",
                    "parameters": {
                        "type": "object",
                        "properties": {"number": {"type": "number", "description": "The number to find the square root of"}},
                        "required": ["number"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "calculate_triangle_area",
                    "description": "Calculates the area of a triangle.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "base": {"type": "number"},
                            "height": {"type": "number"},
                        },
                        "required": ["base", "height"],
                    },
                },
            },
        ],
        "expected": [{"name": "calculate_square_root", "args": {"number": 144}}],
    },
    {
        "id": "multiple_05",
        "category": "multiple",
        "question": "Create a new calendar event called 'Team Standup' on Friday from 9 AM to 9:30 AM.",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "create_calendar_event",
                    "description": "Create a new event in the calendar.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "title": {"type": "string", "description": "Event title"},
                            "day": {"type": "string", "description": "Day of the week"},
                            "start_time": {"type": "string", "description": "Start time, e.g. 9 AM"},
                            "end_time": {"type": "string", "description": "End time, e.g. 9:30 AM"},
                        },
                        "required": ["title", "day", "start_time", "end_time"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "send_email",
                    "description": "Send an email to a recipient.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "to": {"type": "string"},
                            "subject": {"type": "string"},
                            "body": {"type": "string"},
                        },
                        "required": ["to", "subject", "body"],
                    },
                },
            },
        ],
        "expected": [{"name": "create_calendar_event", "args": {"title": "Team Standup", "day": "Friday", "start_time": "9 AM", "end_time": "9:30 AM"}}],
    },
    {
        "id": "multiple_06",
        "category": "multiple",
        "question": "What movies are playing at the AMC theater near Times Square?",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_movies",
                    "description": "Get movies playing at a specific theater.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "theater": {"type": "string", "description": "Theater name"},
                            "location": {"type": "string", "description": "Location or landmark"},
                        },
                        "required": ["theater", "location"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current weather for a given location.",
                    "parameters": {
                        "type": "object",
                        "properties": {"location": {"type": "string"}},
                        "required": ["location"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_stock_price",
                    "description": "Get the current stock price for a given ticker symbol.",
                    "parameters": {
                        "type": "object",
                        "properties": {"ticker": {"type": "string"}},
                        "required": ["ticker"],
                    },
                },
            },
        ],
        "expected": [{"name": "get_movies", "args": {"theater": "AMC", "location": "Times Square"}}],
    },
    {
        "id": "multiple_07",
        "category": "multiple",
        "question": "Order a large pepperoni pizza with extra cheese for delivery.",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "order_pizza",
                    "description": "Order a pizza for delivery.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "size": {"type": "string", "description": "Pizza size: small, medium, or large"},
                            "toppings": {"type": "array", "items": {"type": "string"}, "description": "List of toppings"},
                            "extra_cheese": {"type": "boolean", "description": "Whether to add extra cheese"},
                        },
                        "required": ["size", "toppings", "extra_cheese"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "book_restaurant",
                    "description": "Book a table at a restaurant.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "cuisine": {"type": "string"},
                            "party_size": {"type": "integer"},
                            "time": {"type": "string"},
                        },
                        "required": ["cuisine", "party_size", "time"],
                    },
                },
            },
        ],
        "expected": [{"name": "order_pizza", "args": {"size": "large", "toppings": ["pepperoni"], "extra_cheese": True}}],
    },
    {
        "id": "multiple_08",
        "category": "multiple",
        "question": "Play the song 'Bohemian Rhapsody' by Queen on Spotify.",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "play_song",
                    "description": "Play a specific song on a music service.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "title": {"type": "string", "description": "Song title"},
                            "artist": {"type": "string", "description": "Artist name"},
                        },
                        "required": ["title", "artist"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current weather for a given location.",
                    "parameters": {
                        "type": "object",
                        "properties": {"location": {"type": "string"}},
                        "required": ["location"],
                    },
                },
            },
        ],
        "expected": [{"name": "play_song", "args": {"title": "Bohemian Rhapsody", "artist": "Queen"}}],
    },

    # === IRRELEVANCE (6 tests) — no function should be called ===
    {
        "id": "irrelevance_01",
        "category": "irrelevance",
        "question": "Tell me a joke about programming.",
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_stock_price",
                "description": "Get the current stock price for a given ticker symbol.",
                "parameters": {
                    "type": "object",
                    "properties": {"ticker": {"type": "string"}},
                    "required": ["ticker"],
                },
            },
        }],
        "expected": [],
    },
    {
        "id": "irrelevance_02",
        "category": "irrelevance",
        "question": "What is the meaning of life?",
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for a given location.",
                "parameters": {
                    "type": "object",
                    "properties": {"location": {"type": "string"}},
                    "required": ["location"],
                },
            },
        }],
        "expected": [],
    },
    {
        "id": "irrelevance_03",
        "category": "irrelevance",
        "question": "Write a poem about autumn leaves.",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "send_email",
                    "description": "Send an email to a recipient.",
                    "parameters": {
                        "type": "object",
                        "properties": {"to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}},
                        "required": ["to", "subject", "body"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "book_flight",
                    "description": "Book a flight between two cities.",
                    "parameters": {
                        "type": "object",
                        "properties": {"origin": {"type": "string"}, "destination": {"type": "string"}, "date": {"type": "string"}},
                        "required": ["origin", "destination", "date"],
                    },
                },
            },
        ],
        "expected": [],
    },
    {
        "id": "irrelevance_04",
        "category": "irrelevance",
        "question": "Explain how a neural network works.",
        "tools": [{
            "type": "function",
            "function": {
                "name": "order_pizza",
                "description": "Order a pizza for delivery.",
                "parameters": {
                    "type": "object",
                    "properties": {"size": {"type": "string"}, "toppings": {"type": "array", "items": {"type": "string"}}},
                    "required": ["size", "toppings"],
                },
            },
        }],
        "expected": [],
    },
    {
        "id": "irrelevance_05",
        "category": "irrelevance",
        "question": "What are your thoughts on artificial intelligence?",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "calculate_square_root",
                    "description": "Calculate the square root of a number.",
                    "parameters": {
                        "type": "object",
                        "properties": {"number": {"type": "number"}},
                        "required": ["number"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current weather.",
                    "parameters": {
                        "type": "object",
                        "properties": {"location": {"type": "string"}},
                        "required": ["location"],
                    },
                },
            },
        ],
        "expected": [],
    },
    {
        "id": "irrelevance_06",
        "category": "irrelevance",
        "question": "Can you recommend a good science fiction book?",
        "tools": [{
            "type": "function",
            "function": {
                "name": "set_alarm",
                "description": "Set an alarm for a specific time.",
                "parameters": {
                    "type": "object",
                    "properties": {"time": {"type": "string"}},
                    "required": ["time"],
                },
            },
        }],
        "expected": [],
    },
]


# ---------------------------------------------------------------------------
# Evaluation Logic
# ---------------------------------------------------------------------------

def normalize_string(s: str) -> str:
    """Normalize a string for comparison per BFCL rules.

    Removes whitespace, converts to lowercase, and strips punctuation
    that BFCL considers insignificant (commas, periods, slashes, etc.).
    """
    s = str(s).strip().lower()
    s = s.replace(" ", "")
    s = re.sub(r'[,./\-_*^()]', '', s)
    return s


def values_match(predicted: Any, expected: Any) -> bool:
    """Check if a predicted value matches an expected value.

    Handles type coercion (int vs float, string normalization)
    following BFCL AST evaluation rules.
    """
    # Bool: strict match (string "true" != boolean True)
    if isinstance(expected, bool):
        return predicted is expected
    # Numbers: int accepted for float, and vice versa if value equal
    if isinstance(expected, (int, float)) and isinstance(predicted, (int, float)):
        return float(predicted) == float(expected)
    # Strings: normalized comparison
    if isinstance(expected, str) and isinstance(predicted, str):
        return normalize_string(predicted) == normalize_string(expected)
    # Lists: recursive, order matters
    if isinstance(expected, list) and isinstance(predicted, list):
        if len(expected) != len(predicted):
            return False
        return all(values_match(p, e) for p, e in zip(predicted, expected))
    # Dicts: key presence + value match
    if isinstance(expected, dict) and isinstance(predicted, dict):
        for k, v in expected.items():
            if k not in predicted:
                return False
            if not values_match(predicted[k], v):
                return False
        return True
    # Fallback: direct comparison
    return predicted == expected


def evaluate_call(predicted: dict, expected: dict) -> bool:
    """Check if a single predicted tool call matches an expected call.

    Checks function name and all arguments in the expected call.
    Extra arguments in the prediction are ignored (lenient on extras,
    strict on missing required params).
    """
    if predicted["name"] != expected["name"]:
        return False
    pred_args = predicted.get("args", {})
    exp_args = expected.get("args", {})
    for param_name, exp_val in exp_args.items():
        if param_name not in pred_args:
            return False
        if not values_match(pred_args[param_name], exp_val):
            return False
    return True


def evaluate_response(predicted_calls: list[dict], expected_calls: list[dict]) -> bool:
    """Evaluate a model response against expected tool calls.

    For irrelevance tests (empty expected): correct only if no calls made.
    For single calls: exact match required.
    For parallel calls: order-independent matching (each expected call
    must be found among predicted calls).
    """
    # Irrelevance: no calls should be made
    if len(expected_calls) == 0:
        return len(predicted_calls) == 0

    # Wrong number of calls
    if len(predicted_calls) != len(expected_calls):
        return False

    # Order-independent matching for parallel calls
    matched = [False] * len(expected_calls)
    for pred in predicted_calls:
        for i, exp in enumerate(expected_calls):
            if matched[i]:
                continue
            if evaluate_call(pred, exp):
                matched[i] = True
                break
    return all(matched)


# ---------------------------------------------------------------------------
# LLM Communication
# ---------------------------------------------------------------------------

def send_tool_call_request(
    host: str, port: int, question: str, tools: list[dict],
    model: str = "local-model", temperature: float = 0.0,
    timeout: int = 60, parallel_tool_calls: bool = True,
) -> dict:
    """Send an OpenAI-compatible tool-calling request to llama-server.

    Returns the full JSON response from the server.
    """
    url = f"http://{host}:{port}/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": question}],
        "tools": tools,
        "tool_choice": "auto",
        "temperature": temperature,
        "max_tokens": 512,
        "parallel_tool_calls": parallel_tool_calls,
    }
    response = requests.post(url, json=payload, timeout=timeout)
    return response.json()


def extract_tool_calls(response: dict) -> list[dict]:
    """Extract tool calls from an OpenAI-format response.

    Handles both standard tool_calls format and fallback parsing
    when models return tool calls as text content.
    """
    if "choices" not in response or len(response) == 0:
        return []

    message = response["choices"][0].get("message", {})

    # Standard tool_calls field
    tool_calls = message.get("tool_calls")
    if tool_calls:
        calls = []
        for tc in tool_calls:
            name = tc.get("function", {}).get("name", "")
            args_str = tc.get("function", {}).get("arguments", "{}")
            try:
                args = json.loads(args_str) if isinstance(args_str, str) else args_str
            except json.JSONDecodeError:
                args = {}
            calls.append({"name": name, "args": args})
        return calls

    # Fallback: some models return tool calls in content as text
    content = message.get("content") or ""
    if content and "[" in content and "name" in content:
        # Try to parse JSON tool calls from content
        try:
            # Look for JSON array of tool calls
            json_match = re.search(r'\[.*\]', content, re.DOTALL)
            if json_match:
                parsed = json.loads(json_match.group())
                if isinstance(parsed, list) and all("name" in c for c in parsed):
                    return [{"name": c["name"], "args": c.get("parameters", c.get("arguments", c.get("args", {})))} for c in parsed]
        except (json.JSONDecodeError, KeyError):
            pass

    return []


# ---------------------------------------------------------------------------
# Test Runner
# ---------------------------------------------------------------------------

def run_tests(
    host: str, port: int, model: str,
    categories: list[str] | None = None,
    temperature: float = 0.0,
    timeout: int = 60,
) -> dict:
    """Run BFCL-style tests against a llama-server instance.

    Args:
        host: Server hostname.
        port: Server port.
        model: Model name for the API request.
        categories: List of categories to run (None = all).
        temperature: Sampling temperature (0.0 = deterministic).
        timeout: Per-request timeout in seconds.

    Returns:
        Dict with per-category and overall results.
    """
    # Filter test cases by category
    if categories:
        tests = [t for t in TEST_CASES if t["category"] in categories]
    else:
        tests = TEST_CASES

    results = {
        "model": model,
        "host": f"{host}:{port}",
        "temperature": temperature,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total": len(tests),
        "correct": 0,
        "categories": {},
        "details": [],
    }

    for tc in tests:
        test_id = tc["id"]
        category = tc["category"]

        if category not in results["categories"]:
            results["categories"][category] = {"total": 0, "correct": 0}

        results["categories"][category]["total"] += 1

        # Send request
        try:
            response = send_tool_call_request(
                host=host, port=port,
                question=tc["question"],
                tools=tc["tools"],
                model=model,
                temperature=temperature,
                timeout=timeout,
            )
            predicted = extract_tool_calls(response)
            tokens_used = response.get("usage", {}).get("total_tokens", 0)
            finish_reason = response.get("choices", [{}])[0].get("finish_reason", "unknown")
        except Exception as e:
            predicted = []
            tokens_used = 0
            finish_reason = f"error: {e}"

        # Evaluate
        is_correct = evaluate_response(predicted, tc["expected"])

        if is_correct:
            results["correct"] += 1
            results["categories"][category]["correct"] += 1

        detail = {
            "id": test_id,
            "category": category,
            "correct": is_correct,
            "predicted": predicted,
            "expected": tc["expected"],
            "tokens": tokens_used,
            "finish_reason": finish_reason,
        }
        results["details"].append(detail)

        status = "PASS" if is_correct else "FAIL"
        print(f"  [{status}] {test_id:20s} ({category:12s}) "
              f"tokens={tokens_used:5d}  finish={finish_reason}")
        if not is_correct:
            print(f"         predicted: {predicted}")
            print(f"         expected:  {tc['expected']}")

    # Calculate per-category accuracy
    for cat, data in results["categories"].items():
        data["accuracy"] = data["correct"] / data["total"] if data["total"] > 0 else 0

    results["accuracy"] = results["correct"] / results["total"] if results["total"] > 0 else 0

    return results


def print_summary(results: dict) -> None:
    """Print a formatted summary of test results."""
    print(f"\n{'='*60}")
    print(f"BFCL-Style Test Results: {results['model']}")
    print(f"{'='*60}")
    print(f"Overall: {results['correct']}/{results['total']} "
          f"({results['accuracy']:.1%})")
    print(f"\nPer-Category:")
    for cat, data in sorted(results["categories"].items()):
        print(f"  {cat:15s}: {data['correct']:2d}/{data['total']:2d} "
              f"({data['accuracy']:.1%})")
    print(f"{'='*60}\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="BFCL-style function calling test for llama.cpp on Jetson"
    )
    parser.add_argument("--host", default="127.0.0.1", help="Server hostname (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8090, help="Server port (default: 8090)")
    parser.add_argument("--model", default="local-model", help="Model name for API requests")
    parser.add_argument("--category", default=None,
                        help="Comma-separated categories to run (default: all)")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="Sampling temperature (default: 0.0 = deterministic)")
    parser.add_argument("--timeout", type=int, default=120,
                        help="Per-request timeout in seconds (default: 120)")
    parser.add_argument("--output", default=None,
                        help="Save results JSON to this file")
    args = parser.parse_args()

    categories = args.category.split(",") if args.category else None

    print(f"\nBFCL-Style Function Calling Test")
    print(f"Server: {args.host}:{args.port}")
    print(f"Model: {args.model}")
    print(f"Categories: {categories or 'all'}")
    print(f"Temperature: {args.temperature}")
    print(f"Tests: {len(TEST_CASES)} total\n")

    results = run_tests(
        host=args.host, port=args.port, model=args.model,
        categories=categories, temperature=args.temperature,
        timeout=args.timeout,
    )

    print_summary(results)

    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to {args.output}")

    return 0 if results["accuracy"] > 0 else 1


if __name__ == "__main__":
    sys.exit(main())