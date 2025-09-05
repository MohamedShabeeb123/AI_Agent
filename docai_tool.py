import os
from typing import Dict
from google.api_core.client_options import ClientOptions
from google.cloud import documentai

def process_document_with_docai(
    project_id: str,
    location: str,
    processor_id: str,
    gcs_uri: str,
    mime_type: str = "application/pdf",
) -> Dict:
    """
    Processes a document using Google Cloud Document AI and extracts structured entities.

    Args:
        project_id: The Google Cloud project ID.
        location: The specific location of the Document AI processor (e.g., 'us-central1').
        processor_id: The ID of the Document AI processor to use.
        gcs_uri: The GCS URI of the document to process (e.g., gs://bucket/file.pdf).
        mime_type: The MIME type of the document.

    Returns:
        A dictionary of extracted entities.
    """
    # Determine the correct multi-regional location for the API endpoint and resource name.
    if "eu" in location:
        regional_location = "eu"
    else:
        regional_location = "us"

    api_endpoint = f"{regional_location}-documentai.googleapis.com"

    # You must set the api_endpoint if your processor is not in 'us' or 'eu'
    opts = ClientOptions(api_endpoint=api_endpoint)
    client = documentai.DocumentProcessorServiceClient(client_options=opts)

    # The full resource name of the processor, using the multi-regional location.
    name = client.processor_path(project_id, regional_location, processor_id)

    # Configure the process request
    request = documentai.ProcessRequest(
        name=name,
        gcs_document=documentai.GcsDocument(
            gcs_uri=gcs_uri, mime_type=mime_type
        ),
    )

    # Use the client to process the document
    result = client.process_document(request=request)
    document = result.document

    # Extract entities into a dictionary
    extracted_data = {}
    for entity in document.entities:
        key = entity.type_
        # Normalize value, handling different confidence levels or nested values if needed
        value = entity.mention_text.replace("\n", " ").strip()
        extracted_data[key] = value

    return extracted_data