
import cv2
import numpy as np

from commentary_utils import MODEL_NAME, check_ollama_ready, make_client

client = make_client()

try:
    check_ollama_ready(client)
except RuntimeError as error:
    print("PROBLEM:", error)
    raise SystemExit(1)

print("Ollama is reachable.")
print("Model is available:", MODEL_NAME)

# Create a simple red image to test the model's vision input.
image = np.zeros((200, 200, 3), dtype=np.uint8)
image[:, :] = (0, 0, 255)
ok, buffer = cv2.imencode(".jpg", image)
if not ok:
    raise SystemExit("Could not encode the test image.")

print("Asking the model to describe the test image. The first call can be slow...")
response = client.chat(
    model=MODEL_NAME,
    messages=[
        {
            "role": "user",
            "content": "Describe this image in one short sentence.",
            "images": [buffer.tobytes()],
        }
    ],
    options={
        "num_ctx": 2048,
        "num_predict": 64,
        "num_batch": 64,
    },
)
print("Model says:", response["message"]["content"])
print("Test completed successfully.")