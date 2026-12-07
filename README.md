# Prototype Development for Image Captioning Using the BLIP Model and Gradio Framework

### AIM:
To design and deploy a prototype application for image captioning by utilizing the BLIP image-captioning model and integrating it with the Gradio UI framework for user interaction and evaluation.

---

### PROBLEM STATEMENT:
Manually writing descriptive captions for large collections of images is time-consuming and inconsistent, and raw vision-language models lack an accessible interface for non-technical users. There is a need for an interactive web-based prototype that accepts user-uploaded images and automatically generates accurate, natural-language captions in real time.

---

### DESIGN STEPS:

#### STEP 1: Environment Setup & API Configuration
Import the required Python libraries (`os`, `io`, `base64`, `requests`, `json`, `PIL`, `gradio`) and load the API credentials and model endpoint URL from the environment variables (`.env` file).

#### STEP 2: Image Preprocessing & Model Inference Function
Create a helper function to convert uploaded PIL images into Base64-encoded strings and send them via HTTP POST requests to the BLIP (`Salesforce/blip-image-captioning-base`) image-to-text model endpoint to retrieve the generated caption.

#### STEP 3: Gradio UI Integration & Deployment
Build an interactive web interface using `gr.Interface` with an image upload component, sample example images, and a text output box, then launch the local Gradio server for user interaction and evaluation.

---

### PROGRAM:

```python
import os
import io
import base64
import requests
import json
from PIL import Image
import gradio as gr
from dotenv import load_dotenv, find_dotenv

# Load environment variables
_ = load_dotenv(find_dotenv())
hf_api_key = os.environ['HF_API_KEY']
ENDPOINT_URL = os.environ['HF_API_ITT_BASE']

# Helper function to query the BLIP model endpoint
def get_completion(inputs, parameters=None):
    headers = {
        "Authorization": f"Bearer {hf_api_key}",
        "Content-Type": "application/json"
    }
    data = {"inputs": inputs}
    if parameters is not None:
        data.update({"parameters": parameters})
    response = requests.post(
        ENDPOINT_URL,
        headers=headers,
        data=json.dumps(data)
    )
    return json.loads(response.content.decode("utf-8"))

# Convert PIL image to Base64 string
def image_to_base64_str(pil_image):
    byte_arr = io.BytesIO()
    pil_image.save(byte_arr, format='PNG')
    byte_arr = byte_arr.getvalue()
    return str(base64.b64encode(byte_arr).decode('utf-8'))

# Caption generation function for Gradio
def captioner(image):
    base64_image = image_to_base64_str(image)
    result = get_completion(base64_image)
    return result['generated_text']

# Build and launch Gradio UI
gr.close_all()
demo = gr.Interface(
    fn=captioner,
    inputs=[gr.Image(label="Upload image", type="pil")],
    outputs=[gr.Textbox(label="Caption")],
    title="Image Captioning with BLIP",
    description="Upload any image to generate a descriptive caption using the BLIP model",
    allow_flagging="never",
    examples=[
        "india_gate_monument_architecture.jpg",
        "tamilnadu_india_road_travel.jpg",
        "coffee_beans_coffee_drink.jpg"
    ]
)

demo.launch(share=False, server_port=int(os.environ.get('PORT1', 7860)))
```

---

### OUTPUT:
<img width="1365" height="768" alt="image_127dda24" src="https://github.com/user-attachments/assets/27ef6cb5-285b-4e86-a01f-67c3b1078932" />

### RESULT:
Thus, a prototype application for automatic image captioning using the BLIP vision-language model and the Gradio UI framework was successfully designed, deployed, and evaluated with real-time image inputs.
