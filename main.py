import vertexai
import streamlit as st
import os

from vertexai.preview.generative_models import (
    GenerationConfig,
    GenerativeModel,
    Tool,
    FunctionDeclaration
)

from docai_tool import process_document_with_docai

from dotenv import load_dotenv
load_dotenv()

project_id = os.getenv("project_id")
project_region = os.getenv("region")
docai_processor_id = os.getenv("docai_processor_id") # Add this to your .env file

#Authenticate with Vertex AI
vertexai.init(project=project_id, location=project_region)

# --- DEFINE THE TOOL ---
docai_tool = Tool(
    function_declarations=[
        FunctionDeclaration(
            name="process_document_with_docai",
            description="Processes a document from a Google Cloud Storage URI using Document AI to extract structured key-value pairs (entities).",
            parameters={
                "type": "object",
                "properties": {
                    "gcs_uri": {
                        "type": "string",
                        "description": "The GCS URI of the document to process (e.g., gs://bucket/file.pdf)."
                    }
                },
                "required": ["gcs_uri"]
            },
        )
    ]
)

#Load the Model and pass the tool
model = GenerativeModel(
    "gemini-2.5-flash-lite",
    tools=[docai_tool],
)

def user_interface():
    st.set_page_config("Vertex AI Demo")
    st.header("Vertex AI Local Demo")

    user_question = st.text_input("Ask me anything...")


    if user_question:
        # Use the chat interface for multi-turn conversations and tool use
        chat = model.start_chat()
        response = chat.send_message(user_question)
        
        # Safely access the function call
        part = response.candidates[0].content.parts[0]
        function_call = part.function_call if hasattr(part, "function_call") else None

        # Check if the model wants to call the tool
        if function_call and function_call.name == "process_document_with_docai":
            st.write(f"🤖 Calling Document AI for file: `{function_call.args['gcs_uri']}`")

            # Call the actual Python function
            api_response = process_document_with_docai(
                project_id=project_id,
                location=project_region, # Assuming your processor is in the same region
                processor_id=docai_processor_id,
                gcs_uri=function_call.args['gcs_uri']
            )

            # Send the API response back to the model
            response = chat.send_message(
                f"This is the data extracted from the document: {api_response}"
            )
        
        # Display the final response (either from the tool or a direct answer)
        for part in response.candidates[0].content.parts:
            if part.text:
                st.write(part.text)


if __name__ == "__main__":
      user_interface()