import os

import litellm

mock_key = "sk_fake_API_key"

os.environ["OPENAI_API_KEY"] = mock_key

#MODEL = "openai/gpt-4o-mini"
MODEL = "openai/gpt-6-model"
#MODEL = "gemini/gemini-4-neo"
#MODEL = "anthropic/claude-sonnet-5-5"

# completion
#response = litellm.completion(
#    model = MODEL,
#    messages = [
#        {"role": "system", "content": "Always give short answers."},
#        {"role": "user", "content": "Ciao"},
#    ],
#)

# responses with tools
#response = litellm.responses(
#	model = MODEL,
#	input = "Answer using my documents and current web information.",
#	tools = [
#		{"type": "web_search_preview"},
#		{
#			"type": "file_search",
#			"vector_store_ids": ["vs_test"]
#		}
#	]
#)

# completion with custom API endpoint
response = litellm.completion(
	model = MODEL,
	api_base = "http://127.0.0.1:2000",
	api_key = mock_key,
	messages=[
		{"role": "user", "content": "Hello!"}
	]
)

# Extract response
print(response.choices[0].message.content)
