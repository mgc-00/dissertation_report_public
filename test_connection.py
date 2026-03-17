# test_connection.py
# This file tests that your API key works
# and that GPT-4 responds correctly

# Import the libraries we need
from dotenv import load_dotenv  # reads the .env file
import os                        # accesses environment variables
from openai import OpenAI        # connects to GPT-4

# Step 1: Load the API key from the .env file
load_dotenv()

# Step 2: Read the API key
api_key = os.getenv("OPENAI_API_KEY")

# Step 3: Create the OpenAI client
client = OpenAI(api_key=api_key)

# Step 4: Send a test message to GPT-4
print("Sending test message to GPT-4...")

response = client.chat.completions.create(
    model="gpt-4",
    messages=[
        {
            "role": "user",
            "content": "Please respond with exactly this sentence: API connection successful."
        }
    ]
)

# Step 5: Print the response
print("GPT-4 responded with:")
print(response.choices[0].message.content)