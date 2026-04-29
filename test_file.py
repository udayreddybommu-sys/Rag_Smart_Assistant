import boto3
import json

client = boto3.client("bedrock-runtime", region_name="us-east-1")

def test():
    body = {
        "messages": [
            {
                "role": "user",
                "content": [{"text": "Say hello in one sentence"}]
            }
        ],
        "inferenceConfig": {
            "maxTokens": 100,
            "temperature": 0.7
        }
    }

    response = client.invoke_model(
        modelId="amazon.nova-pro-v1:0",
        body=json.dumps(body),
        contentType="application/json",
        accept="application/json"
    )

    result = json.loads(response["body"].read())
    print(result["output"]["message"]["content"][0]["text"])

test()