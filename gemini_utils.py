import google.generativeai as genai
import os
import logging
from typing import List, Dict, Optional, Any
from typing import List, Dict, Optional, Any, Generator
import io
from PIL import Image
import PyPDF2
from docx import Document
import json
import re

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def initialize_gemini() -> None:
    """
    Initialize Gemini AI with API key from environment variables.
    Sets up default generation configuration.
    """
    try:
        api_key = os.getenv('GOOGLE_API_KEY')
        if not api_key:
            raise ValueError("GOOGLE_API_KEY environment variable is not set")

        genai.configure(api_key=api_key)
        logger.info("Gemini AI initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize Gemini AI: {str(e)}")
        raise


def chat_with_gemini(
        session_id: str,
        prompt: str,
        language: str,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        is_first_message: bool = False
) -> Dict[str, str]:
    try:
        model = genai.GenerativeModel('gemini-1.5-pro')
        context_messages = []

        system_prompt = f"You are a helpful AI assistant. Please respond in {language}. Maintain context from previous messages in this conversation."

        # Add name generation for first message only
        if is_first_message:
            system_prompt += """

IMPORTANT: Since this is the start of a new conversation, please also suggest a short chat title (max 5 words).

Format your response like this:
CHAT_TITLE: [Your suggested title here]
RESPONSE: [Your actual response here]

Example:
CHAT_TITLE: Python Programming Help
RESPONSE: I'd be happy to help you with Python...
"""

        if conversation_history:
            for msg in conversation_history[-10:]:
                if msg["role"] == "user":
                    context_messages.append(f"User: {msg['content']}")
                else:
                    context_messages.append(f"Assistant: {msg['content']}")

        full_prompt = f"{system_prompt}\n\nConversation History:\n" + "\n".join(
            context_messages) + f"\n\nCurrent User Message: {prompt}\n\nAssistant:"

        response = model.generate_content(
            full_prompt,
            generation_config=genai.types.GenerationConfig(
                temperature=0.7,
                max_output_tokens=1000,
                top_p=0.8,
                top_k=40
            )
        )

        raw_response = response.text

        if is_first_message:
            session_name = "New Chat"
            actual_response = raw_response

            # Extract chat title if formatted properly
            if "CHAT_TITLE:" in raw_response and "RESPONSE:" in raw_response:
                try:
                    lines = raw_response.split('\n')
                    for line in lines:
                        if line.startswith('CHAT_TITLE:'):
                            session_name = line.replace('CHAT_TITLE:', '').strip()[:50]
                            break

                    response_start = raw_response.find('RESPONSE:')
                    if response_start != -1:
                        actual_response = raw_response[response_start + 9:].strip()
                except:
                    pass

            return {
                "response": actual_response,
                "session_name": session_name
            }
        else:
            return {"response": raw_response}

    except Exception as e:
        logger.error(f"Error in chat_with_gemini: {str(e)}")
        error_msg = "I apologize, but I'm experiencing technical difficulties. Please try again later."

        if is_first_message:
            return {"response": error_msg, "session_name": "New Chat"}
        else:
            return {"response": error_msg}


# Replace the stream_chat_with_gemini function in gemini_utils.py

def stream_chat_with_gemini(
        session_id: str,
        prompt: str,
        language: str,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        is_first_message: bool = False
) -> Generator[Dict[str, Any], None, None]:
    """
    Stream chat response from Gemini AI with improved session name extraction.
    """
    try:
        model = genai.GenerativeModel('gemini-1.5-pro')
        context_messages = []

        system_prompt = f"You are a helpful AI assistant. Please respond in {language}. Maintain context from previous messages in this conversation."

        if conversation_history:
            for msg in conversation_history[-10:]:
                if msg["role"] == "user":
                    context_messages.append(f"User: {msg['content']}")
                else:
                    context_messages.append(f"Assistant: {msg['content']}")

        full_prompt = f"{system_prompt}\n\nConversation History:\n" + "\n".join(
            context_messages) + f"\n\nCurrent User Message: {prompt}\n\nAssistant:"

        response = model.generate_content(
            full_prompt,
            generation_config=genai.types.GenerationConfig(
                temperature=0.7,
                max_output_tokens=1000,
                top_p=0.8,
                top_k=40
            ),
            stream=True
        )

        full_response = ""
        session_name_extracted = False
        response_content_started = False
        session_name = "New Chat"  # Default name
        collected_chunks_for_name = ""  # Buffer to collect chunks for name extraction

        for chunk in response:
            if chunk.text:
                chunk_text = chunk.text
                full_response += chunk_text

                # For first message, buffer chunks to extract complete session name
                if is_first_message:
                    collected_chunks_for_name += chunk_text

                    # Try to extract session name if we have enough content and haven't extracted yet
                    if not session_name_extracted and ("CHAT_TITLE:" in collected_chunks_for_name):
                        try:
                            # Look for complete CHAT_TITLE line in collected chunks
                            lines = collected_chunks_for_name.split('\n')
                            for line in lines:
                                if line.strip().startswith('CHAT_TITLE:'):
                                    extracted_title = line.replace('CHAT_TITLE:', '').strip()
                                    if extracted_title:  # Only use if non-empty
                                        session_name = extracted_title[:50]  # Limit length
                                        session_name_extracted = True
                                        # Yield session name immediately
                                        yield {"session_name": session_name}
                                        logger.info(f"Extracted session name: {session_name}")
                                        break
                        except Exception as e:
                            logger.warning(f"Failed to extract session name from chunks: {e}")

                    # Clean chunk for display (remove CHAT_TITLE and RESPONSE prefixes)
                    display_chunk = chunk_text

                    # Remove CHAT_TITLE line completely from display
                    if "CHAT_TITLE:" in display_chunk:
                        lines = display_chunk.split('\n')
                        filtered_lines = []
                        for line in lines:
                            if not line.strip().startswith('CHAT_TITLE:'):
                                filtered_lines.append(line)
                        display_chunk = '\n'.join(filtered_lines)

                    # Handle RESPONSE: prefix
                    if "RESPONSE:" in display_chunk and not response_content_started:
                        # Find and remove the RESPONSE: prefix, start sending content after it
                        response_start = display_chunk.find('RESPONSE:')
                        if response_start != -1:
                            display_chunk = display_chunk[response_start + 9:].strip()
                            response_content_started = True
                    elif not response_content_started and "RESPONSE:" not in display_chunk:
                        # Skip chunks that come before RESPONSE: appears
                        continue

                    # Only send non-empty chunks after processing
                    if display_chunk.strip():
                        yield {"chunk": display_chunk}
                else:
                    # For non-first messages, send chunks directly
                    if chunk_text.strip():
                        yield {"chunk": chunk_text}

        # Final processing for session name if not extracted during streaming
        if is_first_message and not session_name_extracted:
            try:
                # Try one more time to extract from full response
                title_match = re.search(r'CHAT_TITLE:\s*(.+?)(?:\n|RESPONSE:|$)', full_response,
                                        re.IGNORECASE | re.DOTALL)
                if title_match:
                    session_name = title_match.group(1).strip()[:50]
                    session_name_extracted = True
                    yield {"session_name": session_name}
                    logger.info(f"Extracted session name from full response: {session_name}")
            except Exception as e:
                logger.warning(f"Final session name extraction failed: {e}")

        # Clean final response for database storage
        actual_response = full_response
        if is_first_message:
            # Remove CHAT_TITLE line from the stored response
            lines = full_response.split('\n')
            filtered_lines = []
            for line in lines:
                if not line.strip().startswith('CHAT_TITLE:'):
                    filtered_lines.append(line)
            temp_response = '\n'.join(filtered_lines)

            # Remove RESPONSE: prefix if present
            if "RESPONSE:" in temp_response:
                response_start = temp_response.find('RESPONSE:')
                if response_start != -1:
                    actual_response = temp_response[response_start + 9:].strip()
            else:
                actual_response = temp_response.strip()

        yield {"full_response": actual_response, "session_name": session_name}
        logger.info(f"Streaming completed. Final session name: {session_name}")

    except Exception as e:
        logger.error(f"Error in stream_chat_with_gemini: {str(e)}")
        error_msg = "I apologize, but I'm experiencing technical difficulties. Please try again later."
        yield {"chunk": error_msg}
        yield {"full_response": error_msg, "session_name": "New Chat"}


def audio_to_text_gemini(audio_bytes: bytes, audio_format: str = "wav", split_lines: bool = False) -> Dict[str, Any]:
    """
    Convert audio to text using Gemini AI.

    Args:
        audio_bytes (bytes): Raw audio data
        audio_format (str): Audio format (wav, mp3, m4a, etc.)
        split_lines (bool): Whether to split transcription into lines

    Returns:
        dict: Transcription results with confidence and language detection
    """
    try:
        # Initialize the model
        model = genai.GenerativeModel('gemini-1.5-pro')

        # Create audio file object
        audio_file = {
            "mime_type": f"audio/{audio_format}",
            "data": audio_bytes
        }

        # Generate transcription with explicit instructions for metadata
        prompt = """Please transcribe this audio file accurately. At the end of your transcription, 
        include these two lines exactly as shown:
        Language: [detected language name]
        Confidence Score: [percentage]%

        Provide the actual transcribed speech/lyrics first, then the metadata lines."""

        response = model.generate_content([prompt, audio_file])
        raw_text = response.text.strip()

        # Parse the response to extract metadata and clean transcription
        transcription, language, confidence = _parse_transcription_response(raw_text)

        # Split into lines if requested
        if split_lines and transcription:
            lines = [line.strip() for line in transcription.split('\n') if line.strip()]
            transcription_data = lines
        else:
            transcription_data = transcription

        result = {
            "text": transcription_data,
            "confidence": confidence,
            "language_detected": language,
            "raw_response": raw_text
        }

        logger.info(f"Audio transcription completed - Language: {language}, Confidence: {confidence}")
        return result

    except Exception as e:
        logger.error(f"Error in audio_to_text_gemini: {str(e)}")
        return {
            "text": "" if not split_lines else [],
            "confidence": 0.0,
            "language_detected": "unknown",
            "error": str(e)
        }


def _parse_transcription_response(raw_text: str) -> tuple:
    """
    Parse Gemini's transcription response to extract clean transcription, language, and confidence.

    Args:
        raw_text (str): Raw response from Gemini

    Returns:
        tuple: (clean_transcription, language, confidence_score)
    """
    import re

    # Default values
    language = "unknown"
    confidence = 0.95
    transcription = raw_text

    try:
        # Look for language pattern (case insensitive)
        language_patterns = [
            r'Language:\s*([^\n\r]+)',
            r'Detected Language:\s*([^\n\r]+)',
            r'Language Detected:\s*([^\n\r]+)'
        ]

        for pattern in language_patterns:
            match = re.search(pattern, raw_text, re.IGNORECASE)
            if match:
                detected_lang = match.group(1).strip()
                # Map common language names to standardized codes
                language = _normalize_language_name(detected_lang)
                break

        # Look for confidence score pattern
        confidence_patterns = [
            r'Confidence Score:\s*(\d+(?:\.\d+)?)%?',
            r'Confidence:\s*(\d+(?:\.\d+)?)%?',
            r'Score:\s*(\d+(?:\.\d+)?)%?'
        ]

        for pattern in confidence_patterns:
            match = re.search(pattern, raw_text, re.IGNORECASE)
            if match:
                conf_value = float(match.group(1))
                # Convert to 0-1 range if it's in percentage (>1)
                confidence = conf_value / 100.0 if conf_value > 1.0 else conf_value
                confidence = min(1.0, max(0.0, confidence))  # Clamp between 0 and 1
                break

        # Remove metadata lines from transcription
        lines_to_remove = [
            r'Language:\s*[^\n\r]+',
            r'Detected Language:\s*[^\n\r]+',
            r'Language Detected:\s*[^\n\r]+',
            r'Confidence Score:\s*\d+(?:\.\d+)?%?',
            r'Confidence:\s*\d+(?:\.\d+)?%?',
            r'Score:\s*\d+(?:\.\d+)?%?'
        ]

        clean_text = raw_text
        for pattern in lines_to_remove:
            clean_text = re.sub(pattern, '', clean_text, flags=re.IGNORECASE)

        # Clean up extra whitespace and empty lines
        lines = [line.strip() for line in clean_text.split('\n') if line.strip()]
        transcription = '\n'.join(lines)

        logger.info(f"Parsed transcription - Language: {language}, Confidence: {confidence}")

    except Exception as e:
        logger.warning(f"Failed to parse transcription metadata: {str(e)}")
        # Fall back to original text without metadata removal

    return transcription, language, confidence


def _normalize_language_name(detected_lang: str) -> str:
    """
    Normalize language names to standardized format.

    Args:
        detected_lang (str): Raw language name from Gemini

    Returns:
        str: Normalized language code or name
    """
    lang_mapping = {
        # English variants
        'english': 'en',
        'en': 'en',
        'eng': 'en',

        # Indian languages
        'tamil': 'ta',
        'hindi': 'hi',
        'malayalam': 'ml',
        'telugu': 'te',
        'kannada': 'kn',
        'bengali': 'bn',
        'gujarati': 'gu',
        'marathi': 'mr',
        'punjabi': 'pa',
        'urdu': 'ur',

        # Other common languages
        'spanish': 'es',
        'french': 'fr',
        'german': 'de',
        'chinese': 'zh',
        'japanese': 'ja',
        'korean': 'ko',
        'arabic': 'ar',
        'russian': 'ru',
        'portuguese': 'pt',
        'italian': 'it'
    }

    normalized = detected_lang.lower().strip()
    return lang_mapping.get(normalized, normalized)


def process_image_gemini(image_bytes: bytes, analysis_type: str = "general") -> Dict[str, Any]:
    """
    Process image with Gemini Vision for analysis.

    Args:
        image_bytes (bytes): Raw image data
        analysis_type (str): Type of analysis ("general", "ocr", "objects", "scene")

    Returns:
        dict: Structured image analysis results
    """
    try:
        # Initialize the model
        model = genai.GenerativeModel('gemini-1.5-pro')

        # Create image object
        image = Image.open(io.BytesIO(image_bytes))

        # Prepare prompt based on analysis type
        prompts = {
            "general": "Analyze this image and provide a detailed description, identify objects, extract any text, and describe the dominant colors.",
            "ocr": "Extract all text content from this image accurately.",
            "objects": "Identify and list all objects visible in this image.",
            "scene": "Describe the scene in this image in detail, including setting, mood, and context."
        }

        prompt = prompts.get(analysis_type, prompts["general"])
        prompt += " Please structure your response as JSON with fields: description, objects_detected (array), text_content, colors (array), confidence_score."

        # Generate analysis
        response = model.generate_content([prompt, image])
        raw_response = response.text

        # Clean up the response text to extract JSON
        cleaned_json = clean_markdown_json(raw_response)

        # Try to parse the cleaned JSON
        try:
            structured_data = json.loads(cleaned_json)

            # Ensure all expected fields are present with defaults
            result = {
                "description": structured_data.get("description", raw_response),
                "objects_detected": structured_data.get("objects_detected", []),
                "text_content": structured_data.get("text_content", ""),
                "colors": structured_data.get("colors", []),
                "confidence_score": structured_data.get("confidence_score", 0.85),
                "raw_response": raw_response
            }

            logger.info(f"Successfully parsed structured JSON for {analysis_type} analysis")
            return result

        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse JSON even after cleaning: {str(e)}")

            # Fallback: try to extract structured data using regex
            fallback_result = extract_structured_fallback(raw_response)
            fallback_result["raw_response"] = raw_response

            return fallback_result

        logger.info(f"Image analysis completed for type: {analysis_type}")
        return result

    except Exception as e:
        logger.error(f"Error in process_image_gemini: {str(e)}")
        return {
            "description": "Error processing image",
            "objects_detected": [],
            "text_content": "",
            "colors": [],
            "confidence_score": 0.0,
            "error": str(e)
        }


def clean_markdown_json(text: str) -> str:
    """
    Remove Markdown code fences and clean up JSON text.

    Args:
        text (str): Raw text that might contain JSON wrapped in markdown

    Returns:
        str: Cleaned JSON string
    """
    # Remove markdown code fences with optional language identifier
    # Patterns: ```json ... ```, ``` ... ```, ```JSON ... ```
    patterns = [
        r'```json\s*(.*?)\s*```',  # ```json ... ```
        r'```JSON\s*(.*?)\s*```',  # ```JSON ... ```
        r'```\s*(.*?)\s*```',  # ``` ... ```
    ]

    cleaned_text = text.strip()

    for pattern in patterns:
        match = re.search(pattern, cleaned_text, re.DOTALL | re.IGNORECASE)
        if match:
            cleaned_text = match.group(1).strip()
            break

    return cleaned_text


def extract_structured_fallback(text: str) -> dict:
    """
    Extract structured data from text using regex patterns as fallback.

    Args:
        text (str): Raw response text

    Returns:
        dict: Extracted structured data with defaults
    """
    result = {
        "description": text,
        "objects_detected": [],
        "text_content": "",
        "colors": [],
        "confidence_score": 0.7
    }

    try:
        # Try to extract objects/items mentioned
        objects_pattern = r'(?:objects?|items?|things?)[^:]*:?\s*\[([^\]]+)\]'
        objects_match = re.search(objects_pattern, text, re.IGNORECASE)
        if objects_match:
            objects_text = objects_match.group(1)
            objects = [obj.strip().strip('"\'') for obj in objects_text.split(',')]
            result["objects_detected"] = objects

        # Try to extract colors
        colors_pattern = r'colors?[^:]*:?\s*\[([^\]]+)\]'
        colors_match = re.search(colors_pattern, text, re.IGNORECASE)
        if colors_match:
            colors_text = colors_match.group(1)
            colors = [color.strip().strip('"\'') for color in colors_text.split(',')]
            result["colors"] = colors

        # Try to extract description
        desc_pattern = r'(?:description|summary)[^:]*:?\s*["\']([^"\']+)["\']'
        desc_match = re.search(desc_pattern, text, re.IGNORECASE)
        if desc_match:
            result["description"] = desc_match.group(1).strip()

        # Try to extract confidence score
        conf_pattern = r'confidence[^:]*:?\s*([0-9.]+)'
        conf_match = re.search(conf_pattern, text, re.IGNORECASE)
        if conf_match:
            try:
                confidence = float(conf_match.group(1))
                result["confidence_score"] = min(1.0, max(0.0, confidence))
            except ValueError:
                pass

        logger.info("Used fallback extraction for structured data")

    except Exception as e:
        logger.warning(f"Fallback extraction failed: {str(e)}")

    return result


def process_file_gemini(file_bytes: bytes, file_type: str, file_name: str) -> Dict[str, Any]:
    """
    Process document files and extract insights using Gemini AI.

    Args:
        file_bytes (bytes): Raw file data
        file_type (str): MIME type (application/pdf, application/docx, text/plain)
        file_name (str): Original filename

    Returns:
        dict: Document analysis with summary, key points, and insights
    """
    try:
        extracted_text = ""

        # Extract text based on file type
        if file_type == "application/pdf":
            pdf_reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
            for page in pdf_reader.pages:
                extracted_text += page.extract_text() + "\n"

        elif file_type in ["application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                           "application/docx"]:
            doc = Document(io.BytesIO(file_bytes))
            for paragraph in doc.paragraphs:
                extracted_text += paragraph.text + "\n"

        elif file_type == "text/plain":
            extracted_text = file_bytes.decode('utf-8')

        else:
            raise ValueError(f"Unsupported file type: {file_type}")

        if not extracted_text.strip():
            raise ValueError("No text could be extracted from the file")

        # Initialize Gemini model
        model = genai.GenerativeModel('gemini-1.5-pro')

        # Prepare analysis prompt
        analysis_prompt = f"""
        Analyze the following document and provide a structured response in JSON format:

        Document Text:
        {extracted_text[:4000]}  # Limit text for API efficiency

        Please provide analysis in this JSON structure:
        {{
            "summary": "Brief summary of the document",
            "key_points": ["key point 1", "key point 2", "key point 3"],
            "entities": ["person names", "organizations", "locations mentioned"],
            "sentiment": "positive/negative/neutral",
            "language": "detected language",
            "topics": ["main topics discussed"]
        }}
        """

        # Generate analysis
        response = model.generate_content(analysis_prompt)
        raw_response = response.text

        # Clean up the response text to extract JSON
        cleaned_json = clean_markdown_json(raw_response)

        # Try to parse the cleaned JSON
        try:
            parsed_data = json.loads(cleaned_json)

            # Ensure all expected fields are present with defaults
            analysis = {
                "summary": parsed_data.get("summary",
                                           raw_response[:500] + "..." if len(raw_response) > 500 else raw_response),
                "key_points": parsed_data.get("key_points", ["Analysis completed"]),
                "entities": parsed_data.get("entities", []),
                "sentiment": parsed_data.get("sentiment", "neutral"),
                "language": parsed_data.get("language", "unknown"),
                "topics": parsed_data.get("topics", []),
                "raw_response": raw_response
            }

            logger.info("Successfully parsed structured JSON for document analysis")

        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse JSON even after cleaning: {str(e)}")

            # Use the existing fallback extraction method
            analysis = extract_structured_fallback(raw_response)
            analysis["raw_response"] = raw_response

        # Prepare final result
        result = {
            "file_name": file_name,
            "file_type": file_type.split('/')[-1].upper(),
            "extracted_text_length": len(extracted_text),
            "summary": analysis.get("summary", ""),
            "key_points": analysis.get("key_points", []),
            "entities": analysis.get("entities", []),
            "sentiment": analysis.get("sentiment", "neutral"),
            "language": analysis.get("language", "unknown"),
            "topics": analysis.get("topics", [])
        }

        logger.info(f"File analysis completed for: {file_name}")
        return result

    except Exception as e:
        logger.error(f"Error in process_file_gemini: {str(e)}")
        return {
            "file_name": file_name,
            "file_type": "ERROR",
            "extracted_text_length": 0,
            "summary": f"Error processing file: {str(e)}",
            "key_points": [],
            "entities": [],
            "sentiment": "neutral",
            "language": "unknown",
            "topics": [],
            "error": str(e)
        }