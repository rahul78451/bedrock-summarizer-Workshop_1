import boto3
import json

def summarize_text(text, max_tokens=300, temperature=0.3):
    """
    Summarizes the given text using Amazon Bedrock's FREE Titan Text Lite model.
    """

    # Initialize Bedrock client
    client = boto3.client('bedrock-runtime', region_name='us-east-1')

    # Titan uses a different request format (not Anthropic messages)
    body = {
        "inputText": f"Summarize the following text in 3–5 bullet points:\n\n{text}",
        "textGenerationConfig": {
            "maxTokenCount": max_tokens,
            "temperature": temperature,
            "topP": 0.9
        }
    }

    # FREE Titan model
    model_id = "amazon.titan-text-lite-v1"

    # Invoke the model
    response = client.invoke_model(
        modelId=model_id,
        body=json.dumps(body),
        accept="application/json",
        contentType="application/json"
    )

    # Parse result
    result = json.loads(response["body"].read())

    # Extract text output
    summary = result["results"][0]["outputText"].strip()

    return summary


# Example usage
if __name__ == "__main__":
    sample_text = """
    Amazon Bedrock provides a way to access powerful foundation models
    without managing infrastructure. It supports multiple models like Claude,
    Amazon Titan, and Llama, allowing developers to build AI applications
    for text generation, summarization, and more.
    """

    print("Summary:\n", summarize_text(sample_text))
