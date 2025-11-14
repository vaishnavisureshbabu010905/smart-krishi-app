# GEMINI.md

## Project Overview

This project is a Python-based backend server that uses the FastAPI framework to provide a RESTful API for interacting with Google's Gemini AI models. It also uses Google Cloud Firestore for data storage.

The application provides the following functionalities:

*   **Chat:** A chat endpoint that uses the Gemini Pro model to generate text-based responses. It supports conversation history and language translation.
*   **Voice-to-Text:** An endpoint that uses the Gemini Pro model to transcribe audio files into text.
*   **Image Processing:** An endpoint that uses the Gemini Pro Vision model to analyze images and provide descriptions, object detection, and OCR.
*   **File Processing:** An endpoint that uses the Gemini Pro model to analyze document files (PDF, DOCX, TXT) and extract summaries, key points, and other insights.
*   **Session Management:** Endpoints for creating, retrieving, and deleting chat sessions.
*   **File Management:** Endpoints for retrieving and deleting user-uploaded files.

## Building and Running

### Prerequisites

*   Python 3.7+
*   Pip

### Installation

1.  Clone the repository.
2.  Install the required dependencies:

    ```bash
    pip install -r requirements.txt
    ```

3.  Set up the environment variables. Create a `.env` file in the root directory and add the following:

    ```
    GOOGLE_API_KEY=AIzaSyC94mC54dpG6IW_9oQGShFwAQXG1ouforU
    GOOGLE_CLOUD_PROJECT_ID=probable-cove-465414-d6
    FIRESTORE_CREDENTIALS_PATH="D:\Projects\SIH\Backend_Test\probable-cove-465414-d6-ed8ab3fd3ef6.json"
    ```

### Running the Application

To run the application, use the following command:

```bash
uvicorn main:app --reload
```

The application will be available at `http://127.0.0.1:8000`.

## Development Conventions

*   **Code Style:** The project follows the PEP 8 style guide for Python code.
*   **Typing:** The project uses type hints for all function signatures.
*   **Logging:** The project uses the `logging` module to log important events and errors.
*   **Error Handling:** The project uses custom exception classes and FastAPI exception handlers to provide consistent error responses.
*   **Modularity:** The project is divided into three main modules:
    *   `main.py`: The main application file that contains the FastAPI endpoints.
    *   `gemini_utils.py`: A module that contains functions for interacting with the Google Gemini API.
    *   `database.py`: A module that contains functions for interacting with the Google Cloud Firestore database.

## Testing

There are no tests in this project yet. TODO: Add tests and instructions on how to run them.