import os

from litellm import completion

os.environ["OPENAI_API_KEY"] = "test key"

# Make a request
response = completion(
    model="openai/gpt-4o-mini",
    messages=[
        {"role": "system", "content": "Always give short answers."},
        {"role": "user", "content": "Ciao"},
    ],
)


# Extract response
print(response.choices[0].message.content)
