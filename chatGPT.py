
import os
from openai import OpenAI


# V1
BASE_URL = "https://mockgpt.wiremockapi.cloud/v1"
API_KEY = "sk-mock"
MODEL = "gpt-4o-mini"

client = OpenAI(
	api_key=API_KEY,
	base_url=BASE_URL
)

def ask_gpt(prompt: str) -> str:
	# client.responses.create(...)          # POST /v1/responses
	# client.chat.completions.create(...)   # POST /v1/chat/completions
	response = client.chat.completions.create(
		model=MODEL,
		messages=[
			{
				"role": "user",
				"content": prompt
			}
		]
	)
	return response.choices[0].message.content

answer = ask_gpt("Hello")
print(answer)


# V2 with instructions
LUCE_INSTRUCTIONS = "..."
age = 12
instructions = LUCE_INSTRUCTIONS.format(age=age)
previous_response_id = None

while True:
	user_message = input("\nUtente: ")

	if user_message.lower() == "esci":
		break

	response = client.responses.create(
		model="gpt-4o-mini",
		instructions=instructions,
		input=user_message,
		previous_response_id=previous_response_id
	)

	print("\nLUCE:", response.output_text)
	previous_response_id = response.id


# V3 with tools
LUCE_INSTRUCTIONS = "..."
response = client.responses.create(
	model="gpt-4o-mini",
	tools=[
		{"type": "web_search"}
	],
	tool_choice="auto",
	input=[
		{
			"role": "developer",
			"content": LUCE_INSTRUCTIONS # instructions inside input
		},
		{
			"role": "user",
			"content": user_message
		}
	]
)

# V4 test without previous_response_id

_input = [
	{
		"role": "developer",
		"content": LUCE_INSTRUCTIONS
	}
]

while True:
	user_message = input("\nUtente: ")
	_input.append({
		"role": "user",
		"content": user_message
	})
	response = client.responses.create(
		model="gpt-4o-mini",
		tools=[
			{"type": "web_search"}
		],
		tool_choice="auto",
		input=_input
	)
	_output = response.output_text
	_input.append({
		"role": "assistant",
		"content": _output
	})
	print("\nLUCE:", _output)
