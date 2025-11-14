from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Depends, status, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import StreamingResponse
from google.cloud import firestore
from pydantic import BaseModel, validator
from typing import Optional, List, Dict, Any
import logging
import os
import time
import uvicorn
from datetime import datetime, timezone
import json
import asyncio
from contextlib import asynccontextmanager

# Import our custom modules
from gemini_utils import (
    initialize_gemini,
    chat_with_gemini,
    audio_to_text_gemini,
    process_image_gemini,
    process_file_gemini
)

from auth import (
    GoogleLoginRequest,
    UserProfileSetupRequest,
    UserProfileResponse,
    AuthTokenResponse,
    AnonymousChatRequest,
    MigrationRequest,
    verify_google_token,
    create_permanent_token,
    get_current_user_id,
    get_optional_user_id,
    verify_token,
    generate_anonymous_user_id,
    is_anonymous_user,
    get_user_context_for_ai
)

from database import (
    get_firestore_client,
    create_new_session,
    save_message,
    fetch_session_history,
    save_file_analysis,
    get_user_sessions,
    delete_session,
    get_user_files,
    delete_user_file,
    update_session_name,
    auto_update_session_name,
    create_or_get_user,
    get_user_profile,
    update_user_profile,
    get_user_context_for_chat,
    delete_user_account,
    create_anonymous_session,
    save_anonymous_message,
    fetch_anonymous_session_history,
    get_anonymous_user_sessions,
    migrate_anonymous_chats_to_user
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# Pydantic Models
class ChatRequest(BaseModel):
    user_id: str
    prompt: str
    language: str = "English"
    session_id: Optional[str] = None

    @validator('user_id')
    def validate_user_id(cls, v):
        if not v or len(v.strip()) == 0:
            raise ValueError('user_id cannot be empty')
        return v.strip()

    @validator('prompt')
    def validate_prompt(cls, v):
        if not v or len(v.strip()) == 0:
            raise ValueError('prompt cannot be empty')
        if len(v) > 10000:
            raise ValueError('prompt too long (max 10000 characters)')
        return v.strip()


class ChatResponse(BaseModel):
    session_id: str
    response: str
    language: str
    message_count: int


class StandardResponse(BaseModel):
    status: str
    data: Dict[str, Any]
    message: Optional[str] = None
    timestamp: str


class HealthResponse(BaseModel):
    status: str
    services: Dict[str, str]
    timestamp: str


# Custom Exception Classes
class GeminiServiceError(Exception):
    """Custom exception for Gemini AI service errors"""
    pass


class DatabaseServiceError(Exception):
    """Custom exception for database service errors"""
    pass


class ValidationError(Exception):
    """Custom exception for validation errors"""
    pass


# Startup and shutdown events
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("Starting FastAPI application...")
    try:
        # Initialize Gemini AI
        initialize_gemini()
        logger.info("Gemini AI initialized successfully")

        # Test Firestore connection
        db = get_firestore_client()
        logger.info("Firestore client initialized successfully")

    except Exception as e:
        logger.error(f"Failed to initialize services: {str(e)}")
        raise

    yield

    # Shutdown
    logger.info("Shutting down FastAPI application...")


# Initialize FastAPI app
app = FastAPI(
    title="Gemini AI FastAPI Backend",
    description="Production-ready FastAPI backend with Google Gemini AI integration",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure this for production
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


# Request logging middleware
@app.middleware("http")
async def log_requests(request, call_next):
    start_time = time.time()

    # Log request
    logger.info(f"Request: {request.method} {request.url}")

    response = await call_next(request)

    # Log response
    process_time = time.time() - start_time
    logger.info(f"Response: {response.status_code} - Time: {process_time:.2f}s")

    return response


# Error handling middleware
@app.exception_handler(ValidationError)
async def validation_exception_handler(request, exc):
    logger.error(f"Validation error: {str(exc)}")
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "status": "error",
            "message": str(exc),
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    )


@app.exception_handler(GeminiServiceError)
async def gemini_service_exception_handler(request, exc):
    logger.error(f"Gemini service error: {str(exc)}")
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={
            "status": "error",
            "message": "AI service temporarily unavailable. Please try again later.",
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    )


@app.exception_handler(DatabaseServiceError)
async def database_service_exception_handler(request, exc):
    logger.error(f"Database service error: {str(exc)}")
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={
            "status": "error",
            "message": "Database service temporarily unavailable. Please try again later.",
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    logger.error(f"Unexpected error: {str(exc)}")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "status": "error",
            "message": "An unexpected error occurred. Please try again later.",
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    )


# Utility functions
def validate_file_size(file: UploadFile, max_size_mb: int) -> None:
    """Validate file size"""
    if hasattr(file, 'size') and file.size:
        if file.size > max_size_mb * 1024 * 1024:
            raise ValidationError(f"File size exceeds {max_size_mb}MB limit")


def validate_file_type(file: UploadFile, allowed_types: List[str]) -> None:
    """Validate file type"""
    if file.content_type not in allowed_types:
        raise ValidationError(f"File type {file.content_type} not supported. Allowed types: {', '.join(allowed_types)}")


# API Endpoints

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint to verify service availability.
    """
    try:
        # Test Gemini API (basic check)
        gemini_status = "connected"
        try:
            # This is a simple check - in production you might want a more comprehensive test
            if not os.getenv('GOOGLE_API_KEY'):
                gemini_status = "configuration_error"
        except Exception:
            gemini_status = "error"

        # Test Firestore connection
        firestore_status = "connected"
        try:
            db = get_firestore_client()
            # Simple connectivity test
            test_doc = db.collection('health_check').document('test')
            test_doc.set({'timestamp': datetime.now(timezone.utc)})
            test_doc.delete()
        except Exception as e:
            logger.error(f"Firestore health check failed: {str(e)}")
            firestore_status = "error"

        overall_status = "healthy" if gemini_status == "connected" and firestore_status == "connected" else "degraded"

        return HealthResponse(
            status=overall_status,
            services={
                "gemini": gemini_status,
                "firestore": firestore_status
            },
            timestamp=datetime.now(timezone.utc).isoformat()
        )

    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Service health check failed"
        )


@app.post("/api/v1/chat", response_model=StandardResponse)
async def chat_endpoint(request: ChatRequest):
    try:
        # Create new session if not provided
        if not request.session_id:
            session_id = create_new_session(request.user_id, request.language)
            is_new_session = True
        else:
            session_id = request.session_id
            is_new_session = False

        conversation_history = fetch_session_history(request.user_id, session_id, limit=20)

        save_success = save_message(
            user_id=request.user_id,
            session_id=session_id,
            role="user",
            content=request.prompt,
            language=request.language
        )

        if not save_success:
            raise DatabaseServiceError("Failed to save user message")

        auto_update_session_name(request.user_id, session_id, request.prompt)

        # Get AI response with session name if first message
        try:
            ai_result = chat_with_gemini(
                session_id=session_id,
                prompt=request.prompt,
                language=request.language,
                conversation_history=conversation_history,
                is_first_message=is_new_session
            )

            ai_response = ai_result["response"]
            session_name = ai_result.get("session_name", "New Chat")

        except Exception as e:
            logger.error(f"Gemini AI error: {str(e)}")
            raise GeminiServiceError(f"Failed to get AI response: {str(e)}")

        save_message(
            user_id=request.user_id,
            session_id=session_id,
            role="assistant",
            content=ai_response,
            language=request.language
        )

        # Update session name for new sessions
        if is_new_session and session_name != "New Chat":
            update_session_name(request.user_id, session_id, session_name)

        message_count = len(conversation_history) + 2

        return StandardResponse(
            status="success",
            data={
                "session_id": session_id,
                "session_name": session_name,
                "response": ai_response,
                "language": request.language,
                "message_count": message_count,
                "is_new_session": is_new_session
            },
            message="Chat response generated successfully",
            timestamp=datetime.now(timezone.utc).isoformat()
        )

    except (GeminiServiceError, DatabaseServiceError):
        raise
    except Exception as e:
        logger.error(f"Unexpected error in chat endpoint: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to process chat request"
        )


@app.post("/api/v1/chat/stream")
async def chat_stream_endpoint(request: ChatRequest):
    """
    Stream chat response from Gemini AI in real-time.
    """
    try:
        # Import here to avoid circular imports
        from gemini_utils import stream_chat_with_gemini

        # Create new session if not provided
        if not request.session_id:
            session_id = create_new_session(request.user_id, request.language)
            is_new_session = True
        else:
            session_id = request.session_id
            is_new_session = False

        conversation_history = fetch_session_history(request.user_id, session_id, limit=20)

        # Save user message
        save_success = save_message(
            user_id=request.user_id,
            session_id=session_id,
            role="user",
            content=request.prompt,
            language=request.language
        )

        if not save_success:
            raise DatabaseServiceError("Failed to save user message")

        auto_update_session_name(request.user_id, request.session_id, request.prompt)

        async def generate_stream():
            try:
                full_response = ""
                session_name = "New Chat"
                session_name_sent = False

                # Send initial metadata
                initial_data = {
                    "type": "start",
                    "session_id": session_id,
                    "is_new_session": is_new_session
                }
                yield f"data: {json.dumps(initial_data)}\n\n"

                for chunk_data in stream_chat_with_gemini(
                        session_id=session_id,
                        prompt=request.prompt,
                        language=request.language,
                        conversation_history=conversation_history,
                        is_first_message=is_new_session
                ):
                    if "chunk" in chunk_data:
                        # Send text chunk to frontend
                        chunk_response = {
                            "type": "chunk",
                            "content": chunk_data["chunk"],
                            "session_id": session_id
                        }
                        yield f"data: {json.dumps(chunk_response)}\n\n"

                    elif "session_name" in chunk_data and is_new_session and not session_name_sent:
                        # Handle session name ONLY for new sessions
                        session_name = chunk_data["session_name"]

                        # Update in Firestore immediately
                        if session_name != "New Chat":
                            update_session_name(request.user_id, session_id, session_name)

                        # Send session name to frontend immediately
                        name_response = {
                            "type": "metadata",
                            "session_name": session_name,
                            "session_id": session_id
                        }
                        yield f"data: {json.dumps(name_response)}\n\n"
                        session_name_sent = True

                    elif "full_response" in chunk_data:
                        full_response = chunk_data["full_response"]
                        # Get final session name if not already extracted
                        if is_new_session and not session_name_sent:
                            session_name = chunk_data.get("session_name", "New Chat")

                # Save complete response to database
                if full_response:
                    save_message(
                        user_id=request.user_id,
                        session_id=session_id,
                        role="assistant",
                        content=full_response,
                        language=request.language
                    )

                # Send completion signal
                completion_data = {
                    "type": "complete",
                    "session_id": session_id,
                    "session_name": session_name,
                    "message_count": len(conversation_history) + 2
                }
                yield f"data: {json.dumps(completion_data)}\n\n"

                # Send final end signal
                yield "data: {\"type\": \"end\"}\n\n"

            except Exception as e:
                logger.error(f"Error in stream generation: {str(e)}")
                error_data = {
                    "type": "error",
                    "message": "Stream interrupted",
                    "error": str(e)
                }
                yield f"data: {json.dumps(error_data)}\n\n"

        return StreamingResponse(
            generate_stream(),
            media_type="text/plain",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "Access-Control-Allow-Origin": "*",
                "Access-Control-Allow-Headers": "*",
                "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
                "X-Accel-Buffering": "no",
            }
        )

    except (GeminiServiceError, DatabaseServiceError):
        raise
    except Exception as e:
        logger.error(f"Unexpected error in chat stream endpoint: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to process chat stream request"
        )


# Also add this OPTIONS handler for CORS preflight requests:
@app.options("/api/v1/chat/stream")
async def chat_stream_options():
    return JSONResponse(
        content={},
        headers={
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": "POST, OPTIONS",
            "Access-Control-Allow-Headers": "*",
        }
    )

@app.post("/api/v1/voice-to-text", response_model=StandardResponse)
async def voice_to_text_endpoint(
        audio_file: UploadFile = File(...),
        user_id: str = Form(...),
        split_lines: bool = Form(False)
):
    """
    Convert audio file to text using Gemini AI.
    """
    try:
        # Validate inputs
        if not user_id.strip():
            raise ValidationError("user_id is required")

        # Validate file type
        allowed_audio_types = [
            "audio/wav", "audio/mp3", "audio/mpeg",
            "audio/m4a", "audio/aac", "audio/ogg"
        ]
        validate_file_type(audio_file, allowed_audio_types)
        validate_file_size(audio_file, max_size_mb=25)

        # Read audio file
        audio_bytes = await audio_file.read()

        # Extract audio format
        audio_format = audio_file.content_type.split('/')[-1]
        if audio_format == "mpeg":
            audio_format = "mp3"

        # Process with Gemini
        try:
            transcription_result = audio_to_text_gemini(audio_bytes, audio_format)
        except Exception as e:
            logger.error(f"Audio transcription error: {str(e)}")
            raise GeminiServiceError(f"Failed to transcribe audio: {str(e)}")

        # Log for analytics (without sensitive content)
        logger.info(f"Audio transcribed for user {user_id}, confidence: {transcription_result.get('confidence', 0)}")

        return StandardResponse(
            status="success",
            data={
                "transcription": transcription_result.get("text", ""),
                "confidence": transcription_result.get("confidence", 0.0),
                "language_detected": transcription_result.get("language_detected", "unknown"),
                "file_name": audio_file.filename,
                "file_size": len(audio_bytes)
            },
            message="Audio transcribed successfully",
            timestamp=datetime.now(timezone.utc).isoformat()
        )

    except (ValidationError, GeminiServiceError):
        raise
    except Exception as e:
        logger.error(f"Unexpected error in voice-to-text endpoint: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to process audio file"
        )


@app.post("/api/v1/image-process", response_model=StandardResponse)
async def image_process_endpoint(
        image_file: UploadFile = File(...),
        user_id: str = Form(...),
        analysis_type: str = Form("general")
):
    """
    Process image file for analysis using Gemini Vision.
    """
    try:
        # Validate inputs
        if not user_id.strip():
            raise ValidationError("user_id is required")

        if analysis_type not in ["general", "ocr", "objects", "scene"]:
            analysis_type = "general"

        # Validate file type
        allowed_image_types = [
            "image/jpeg", "image/jpg", "image/png",
            "image/gif", "image/webp"
        ]
        validate_file_type(image_file, allowed_image_types)
        validate_file_size(image_file, max_size_mb=10)

        # Read image file
        image_bytes = await image_file.read()

        # Process with Gemini Vision
        try:
            analysis_result = process_image_gemini(image_bytes, analysis_type)
        except Exception as e:
            logger.error(f"Image processing error: {str(e)}")
            raise GeminiServiceError(f"Failed to process image: {str(e)}")

        # Log for analytics
        logger.info(
            f"Image processed for user {user_id}, type: {analysis_type}, confidence: {analysis_result.get('confidence_score', 0)}")

        return StandardResponse(
            status="success",
            data={
                "analysis": analysis_result,
                "analysis_type": analysis_type,
                "file_name": image_file.filename,
                "file_size": len(image_bytes),
                "file_type": image_file.content_type
            },
            message="Image processed successfully",
            timestamp=datetime.now(timezone.utc).isoformat()
        )

    except (ValidationError, GeminiServiceError):
        raise
    except Exception as e:
        logger.error(f"Unexpected error in image-process endpoint: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to process image file"
        )


@app.post("/api/v1/file-process", response_model=StandardResponse)
async def file_process_endpoint(
        file: UploadFile = File(...),
        user_id: str = Form(...)
):
    """
    Process document files for analysis using Gemini AI.
    """
    try:
        # Validate inputs
        if not user_id.strip():
            raise ValidationError("user_id is required")

        # Validate file type
        allowed_doc_types = [
            "application/pdf",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "application/msword",
            "text/plain"
        ]
        validate_file_type(file, allowed_doc_types)
        validate_file_size(file, max_size_mb=50)

        # Read file
        file_bytes = await file.read()

        # Process with Gemini
        try:
            analysis_result = process_file_gemini(
                file_bytes=file_bytes,
                file_type=file.content_type,
                file_name=file.filename
            )
        except Exception as e:
            logger.error(f"File processing error: {str(e)}")
            raise GeminiServiceError(f"Failed to process file: {str(e)}")

        # Save analysis to Firestore
        try:
            file_id = save_file_analysis(
                user_id=user_id,
                file_name=file.filename,
                file_type=file.content_type,
                analysis=analysis_result
            )
        except Exception as e:
            logger.error(f"Failed to save file analysis: {str(e)}")
            # Continue without saving - return analysis anyway
            file_id = None

        # Log for analytics
        logger.info(f"File processed for user {user_id}, file: {file.filename}, size: {len(file_bytes)}")

        return StandardResponse(
            status="success",
            data={
                "analysis": analysis_result,
                "file_id": file_id,
                "file_name": file.filename,
                "file_size": len(file_bytes),
                "file_type": file.content_type
            },
            message="File processed successfully",
            timestamp=datetime.now(timezone.utc).isoformat()
        )

    except (ValidationError, GeminiServiceError):
        raise
    except Exception as e:
        logger.error(f"Unexpected error in file-process endpoint: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to process file"
        )


@app.get("/api/v1/sessions/{user_id}", response_model=StandardResponse)
async def get_user_sessions_endpoint(
        user_id: str,
        limit: int = 20,
        offset: int = 0
):
    """
    Retrieve user's chat sessions with pagination.
    """
    try:
        # Validate inputs
        if not user_id.strip():
            raise ValidationError("user_id is required")

        if limit > 100:
            limit = 100  # Cap limit for performance

        # Fetch sessions from database
        try:
            sessions = get_user_sessions(user_id, limit)
        except Exception as e:
            logger.error(f"Database error fetching sessions: {str(e)}")
            raise DatabaseServiceError(f"Failed to fetch sessions: {str(e)}")

        return StandardResponse(
            status="success",
            data={
                "sessions": sessions,
                "total_returned": len(sessions),
                "limit": limit,
                "offset": offset
            },
            message="Sessions retrieved successfully",
            timestamp=datetime.now(timezone.utc).isoformat()
        )

    except (ValidationError, DatabaseServiceError):
        raise
    except Exception as e:
        logger.error(f"Unexpected error in get sessions endpoint: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve sessions"
        )


@app.delete("/api/v1/sessions/{user_id}/{session_id}", response_model=StandardResponse)
async def delete_session_endpoint(user_id: str, session_id: str):
    """
    Delete a specific chat session and all its messages.
    """
    try:
        # Validate inputs
        if not user_id.strip() or not session_id.strip():
            raise ValidationError("user_id and session_id are required")

        # Delete session from database
        try:
            success = delete_session(user_id, session_id)
        except Exception as e:
            logger.error(f"Database error deleting session: {str(e)}")
            raise DatabaseServiceError(f"Failed to delete session: {str(e)}")

        if not success:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Session not found or already deleted"
            )

        return StandardResponse(
            status="success",
            data={
                "user_id": user_id,
                "session_id": session_id,
                "deleted": True
            },
            message="Session deleted successfully",
            timestamp=datetime.now(timezone.utc).isoformat()
        )

    except (ValidationError, DatabaseServiceError):
        raise
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Unexpected error in delete session endpoint: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to delete session"
        )


@app.get("/api/v1/files/{user_id}", response_model=StandardResponse)
async def get_user_files_endpoint(
        user_id: str,
        limit: int = 20
):
    """
    Retrieve user's processed files.
    """
    try:
        # Validate inputs
        if not user_id.strip():
            raise ValidationError("user_id is required")

        if limit > 100:
            limit = 100  # Cap limit for performance

        # Fetch files from database
        try:
            files = get_user_files(user_id, limit)
        except Exception as e:
            logger.error(f"Database error fetching files: {str(e)}")
            raise DatabaseServiceError(f"Failed to fetch files: {str(e)}")

        return StandardResponse(
            status="success",
            data={
                "files": files,
                "total_returned": len(files),
                "limit": limit
            },
            message="Files retrieved successfully",
            timestamp=datetime.now(timezone.utc).isoformat()
        )

    except (ValidationError, DatabaseServiceError):
        raise
    except Exception as e:
        logger.error(f"Unexpected error in get files endpoint: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve files"
        )


@app.delete("/api/v1/files/{user_id}/{file_id}", response_model=StandardResponse)
async def delete_file_endpoint(user_id: str, file_id: str):
    """
    Delete a user's processed file record.
    """
    try:
        # Validate inputs
        if not user_id.strip() or not file_id.strip():
            raise ValidationError("user_id and file_id are required")

        # Delete file from database
        try:
            success = delete_user_file(user_id, file_id)
        except Exception as e:
            logger.error(f"Database error deleting file: {str(e)}")
            raise DatabaseServiceError(f"Failed to delete file: {str(e)}")

        if not success:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="File not found or already deleted"
            )

        return StandardResponse(
            status="success",
            data={
                "user_id": user_id,
                "file_id": file_id,
                "deleted": True
            },
            message="File deleted successfully",
            timestamp=datetime.now(timezone.utc).isoformat()
        )

    except (ValidationError, DatabaseServiceError):
        raise
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Unexpected error in delete file endpoint: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to delete file"
        )


# Additional utility endpoints

@app.get("/api/v1/session/{user_id}/{session_id}/history", response_model=StandardResponse)
async def get_session_history_endpoint(
        user_id: str,
        session_id: str,
        limit: int = 50
):
    """
    Get conversation history for a specific session.
    """
    try:
        # Validate inputs
        if not user_id.strip() or not session_id.strip():
            raise ValidationError("user_id and session_id are required")

        if limit > 200:
            limit = 200  # Cap limit for performance

        # Fetch history from database
        try:
            history = fetch_session_history(user_id, session_id, limit)
        except Exception as e:
            logger.error(f"Database error fetching history: {str(e)}")
            raise DatabaseServiceError(f"Failed to fetch history: {str(e)}")

        return StandardResponse(
            status="success",
            data={
                "session_id": session_id,
                "messages": history,
                "message_count": len(history),
                "limit": limit
            },
            message="Session history retrieved successfully",
            timestamp=datetime.now(timezone.utc).isoformat()
        )

    except (ValidationError, DatabaseServiceError):
        raise
    except Exception as e:
        logger.error(f"Unexpected error in get session history endpoint: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve session history"
        )

@app.get("/api/v1/sections/{user_id}", response_model=StandardResponse)
async def get_user_sections_endpoint(user_id: str, limit: int = 50):
    try:
        sessions = get_user_sessions(user_id, limit)
        sections = [{
            "section_id": s["session_id"],
            "section_name": s.get("session_name", "Unnamed Chat"),
            "created_at": s["created_at"],
            "message_count": s["message_count"]
        } for s in sessions]

        return StandardResponse(
            status="success",
            data={"sections": sections},
            message="Sections retrieved successfully",
            timestamp=datetime.now(timezone.utc).isoformat()
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail="Failed to retrieve sections")

@app.get("/api/v1/section/{user_id}/{section_id}/messages", response_model=StandardResponse)
async def get_section_messages_endpoint(user_id: str, section_id: str, limit: int = 100):
    try:
        messages = fetch_session_history(user_id, section_id, limit)
        return StandardResponse(
            status="success",
            data={
                "section_id": section_id,
                "messages": messages,
                "total_messages": len(messages)
            },
            message="Messages retrieved successfully",
            timestamp=datetime.now(timezone.utc).isoformat()
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail="Failed to retrieve messages")


# Add these new endpoints to your main.py file

# New Pydantic model for session creation
class CreateSessionRequest(BaseModel):
    user_id: str
    language: str = "English"

    @validator('user_id')
    def validate_user_id(cls, v):
        if not v or len(v.strip()) == 0:
            raise ValueError('user_id cannot be empty')
        return v.strip()


@app.post("/api/v1/session/create", response_model=StandardResponse)
async def create_session_endpoint(request: CreateSessionRequest):
    """
    Create a new chat session for a user.
    This should be called before starting any conversation.
    """
    try:
        # Create new session
        session_id = create_new_session(request.user_id, request.language)

        return StandardResponse(
            status="success",
            data={
                "session_id": session_id,
                "user_id": request.user_id,
                "language": request.language,
                "session_name": "New Chat",
                "created_at": datetime.now(timezone.utc).isoformat()
            },
            message="Session created successfully",
            timestamp=datetime.now(timezone.utc).isoformat()
        )

    except Exception as e:
        logger.error(f"Error creating session: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create session"
        )


# New endpoint to check session status
@app.get("/api/v1/session/{user_id}/{session_id}/status", response_model=StandardResponse)
async def get_session_status_endpoint(user_id: str, session_id: str):
    """
    Get the current status and metadata of a session.
    """
    try:
        db = get_firestore_client()
        session_ref = (db.collection('users')
                       .document(user_id)
                       .collection('sessions')
                       .document(session_id))

        session_doc = session_ref.get()
        if not session_doc.exists:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Session not found"
            )

        session_data = session_doc.to_dict()

        return StandardResponse(
            status="success",
            data={
                "session_id": session_id,
                "user_id": user_id,
                "session_name": session_data.get('session_name', 'New Chat'),
                "message_count": session_data.get('message_count', 0),
                "language": session_data.get('language', 'English'),
                "created_at": session_data.get('created_at'),
                "updated_at": session_data.get('updated_at'),
                "status": session_data.get('status', 'active'),
                "last_message": session_data.get('last_message', ''),
                "is_new_session": session_data.get('message_count', 0) == 0
            },
            message="Session status retrieved successfully",
            timestamp=datetime.now(timezone.utc).isoformat()
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting session status: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to get session status"
        )


# Add this debug endpoint to your main.py (remove in production)

@app.get("/api/v1/debug/session/{user_id}/{session_id}", response_model=StandardResponse)
async def debug_session_endpoint(user_id: str, session_id: str):
    """
    Debug endpoint to check session state and name update capability.
    Remove this in production.
    """
    try:
        from database import debug_session_name_flow

        debug_info = debug_session_name_flow(user_id, session_id)

        return StandardResponse(
            status="success",
            data={
                "debug_info": debug_info,
                "user_id": user_id,
                "session_id": session_id
            },
            message="Debug information retrieved",
            timestamp=datetime.now(timezone.utc).isoformat()
        )

    except Exception as e:
        logger.error(f"Debug endpoint error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Debug endpoint failed"
        )


@app.post("/api/v1/debug/update-session-name", response_model=StandardResponse)
async def debug_update_session_name_endpoint(
        user_id: str = Form(...),
        session_id: str = Form(...),
        session_name: str = Form(...),
        force_update: bool = Form(False)
):
    """
    Debug endpoint to manually test session name updates.
    Remove this in production.
    """
    try:
        from database import update_session_name

        success = update_session_name(user_id, session_id, session_name, force_update)

        return StandardResponse(
            status="success" if success else "failed",
            data={
                "update_successful": success,
                "user_id": user_id,
                "session_id": session_id,
                "new_session_name": session_name,
                "force_update": force_update
            },
            message="Session name update attempted",
            timestamp=datetime.now(timezone.utc).isoformat()
        )

    except Exception as e:
        logger.error(f"Debug update session name error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Debug update failed"
        )


class RenameSessionRequest(BaseModel):
    user_id: str
    session_id: str
    new_name: Optional[str] = None  # If None, auto-generate from latest query

    @validator('user_id')
    def validate_user_id(cls, v):
        if not v or len(v.strip()) == 0:
            raise ValueError('user_id cannot be empty')
        return v.strip()

    @validator('session_id')
    def validate_session_id(cls, v):
        if not v or len(v.strip()) == 0:
            raise ValueError('session_id cannot be empty')
        return v.strip()


@app.post("/api/v1/session/rename", response_model=StandardResponse)
async def rename_session_endpoint(request: RenameSessionRequest):
    """
    Rename a chat session automatically or manually.
    - If new_name is provided, use it (manual rename)
    - If new_name is None, auto-generate from latest user query
    - Won't overwrite manually set names with auto-generated ones
    """
    try:
        from gemini_utils import chat_with_gemini

        db = get_firestore_client()

        # Get session data
        session_ref = (db.collection('users')
                       .document(request.user_id)
                       .collection('sessions')
                       .document(request.session_id))

        session_doc = session_ref.get()
        if not session_doc.exists:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Session not found"
            )

        session_data = session_doc.to_dict()
        current_name = session_data.get('session_name', 'New Chat')
        is_manually_renamed = session_data.get('manually_renamed', False)

        # Determine new name
        if request.new_name:
            # Manual rename - always allowed
            new_session_name = request.new_name.strip()[:50]
            is_manual_rename = True
        else:
            # Auto-rename - only if not manually renamed before
            if is_manually_renamed and current_name != 'New Chat':
                return StandardResponse(
                    status="skipped",
                    data={
                        "session_id": request.session_id,
                        "current_name": current_name,
                        "renamed": False,
                        "reason": "Session was manually renamed, auto-rename skipped"
                    },
                    message="Session already has manual name",
                    timestamp=datetime.now(timezone.utc).isoformat()
                )

            # Get latest user message to generate name from
            latest_query = await get_latest_user_query(request.user_id, request.session_id)
            if not latest_query:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="No user messages found to generate name from"
                )

            # Generate session name using Gemini
            try:
                name_prompt = f"Generate a short, descriptive title (max 4-5 words) for a chat session based on this user query: '{latest_query[:200]}'. Return only the title, no additional text."

                result = chat_with_gemini(
                    session_id=request.session_id,
                    prompt=name_prompt,
                    language="English",
                    conversation_history=[]
                )

                generated_name = result.get("response", "").strip()
                # Clean up the response
                new_session_name = generated_name.replace('"', '').replace("'", "")[:50]
                if not new_session_name:
                    new_session_name = f"Chat about {latest_query[:20]}..."

            except Exception as e:
                logger.error(f"Error generating session name: {str(e)}")
                # Fallback to query-based name
                new_session_name = f"Chat about {latest_query[:25]}..."

            is_manual_rename = False

        # Update session with new name
        update_data = {
            'session_name': new_session_name,
            'manually_renamed': is_manual_rename,
            'updated_at': datetime.now(timezone.utc)
        }

        session_ref.update(update_data)

        logger.info(f"Session {request.session_id} renamed to: '{new_session_name}' (manual: {is_manual_rename})")

        return StandardResponse(
            status="success",
            data={
                "session_id": request.session_id,
                "old_name": current_name,
                "new_name": new_session_name,
                "renamed": True,
                "manual_rename": is_manual_rename
            },
            message="Session renamed successfully",
            timestamp=datetime.now(timezone.utc).isoformat()
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error renaming session: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to rename session"
        )


# Helper function for the rename endpoint
async def get_latest_user_query(user_id: str, session_id: str) -> Optional[str]:
    """Get the latest user message from a session"""
    try:
        db = get_firestore_client()

        messages_ref = (db.collection('users')
                        .document(user_id)
                        .collection('sessions')
                        .document(session_id)
                        .collection('messages')
                        .where('role', '==', 'user')
                        .order_by('timestamp', direction=firestore.Query.DESCENDING)
                        .limit(1))

        messages = messages_ref.stream()
        for msg in messages:
            return msg.to_dict().get('content', '')

        return None

    except Exception as e:
        logger.error(f"Error getting latest user query: {str(e)}")
        return None


# Updated Universal Chat Request Model
class UniversalChatRequest(BaseModel):
    prompt: str
    language: str = "English"
    session_id: Optional[str] = None
    anonymous_user_id: Optional[str] = None

    @validator('prompt')
    def validate_prompt(cls, v):
        if not v or len(v.strip()) == 0:
            raise ValueError('prompt cannot be empty')
        if len(v) > 10000:
            raise ValueError('prompt too long (max 10000 characters)')
        return v.strip()


@app.post("/api/v1/chat/universal", response_model=StandardResponse)
async def universal_chat_endpoint(
        request: UniversalChatRequest,
        authorization: Optional[str] = Header(None, alias="Authorization")
):
    """Universal chat endpoint that handles both authenticated and anonymous users."""
    try:
        # Determine if user is authenticated
        authenticated_user_id = get_optional_user_id(authorization)

        if authenticated_user_id:
            # Handle authenticated user
            user_context = get_user_context_for_chat(authenticated_user_id)

            # Create new session if not provided
            if not request.session_id:
                session_id = create_new_session(authenticated_user_id, request.language)
                is_new_session = True
            else:
                session_id = request.session_id
                is_new_session = False

            conversation_history = fetch_session_history(authenticated_user_id, session_id, limit=20)

            # Save user message
            save_success = save_message(
                user_id=authenticated_user_id,
                session_id=session_id,
                role="user",
                content=request.prompt,
                language=request.language
            )

            if not save_success:
                raise DatabaseServiceError("Failed to save user message")

            auto_update_session_name(authenticated_user_id, session_id, request.prompt)

            # Get AI response with personalization
            try:
                personalized_prompt = f"{user_context}\n\nUser Query: {request.prompt}"

                ai_result = chat_with_gemini(
                    session_id=session_id,
                    prompt=personalized_prompt,
                    language=request.language,
                    conversation_history=conversation_history,
                    is_first_message=is_new_session
                )

                ai_response = ai_result["response"]
                session_name = ai_result.get("session_name", "New Chat")

            except Exception as e:
                logger.error(f"Gemini AI error: {str(e)}")
                raise GeminiServiceError(f"Failed to get AI response: {str(e)}")

            # Save AI response
            save_message(
                user_id=authenticated_user_id,
                session_id=session_id,
                role="assistant",
                content=ai_response,
                language=request.language
            )

            if is_new_session and session_name != "New Chat":
                update_session_name(authenticated_user_id, session_id, session_name)

            return StandardResponse(
                status="success",
                data={
                    "session_id": session_id,
                    "session_name": session_name,
                    "response": ai_response,
                    "language": request.language,
                    "message_count": len(conversation_history) + 2,
                    "is_new_session": is_new_session,
                    "user_type": "authenticated",
                    "personalized": True
                },
                message="Chat response generated successfully (authenticated)",
                timestamp=datetime.now(timezone.utc).isoformat()
            )

        else:
            # Handle anonymous user
            anonymous_user_id = request.anonymous_user_id or generate_anonymous_user_id()

            # Create new anonymous session if not provided
            if not request.session_id:
                session_id = create_anonymous_session(anonymous_user_id, request.language)
                is_new_session = True
            else:
                session_id = request.session_id
                is_new_session = False

            conversation_history = fetch_anonymous_session_history(anonymous_user_id, session_id, limit=20)

            # Save anonymous user message
            save_success = save_anonymous_message(
                anonymous_user_id=anonymous_user_id,
                session_id=session_id,
                role="user",
                content=request.prompt,
                language=request.language
            )

            if not save_success:
                raise DatabaseServiceError("Failed to save anonymous message")

            # Get AI response without personalization
            try:
                ai_result = chat_with_gemini(
                    session_id=session_id,
                    prompt=request.prompt,  # No personalization for anonymous users
                    language=request.language,
                    conversation_history=conversation_history,
                    is_first_message=is_new_session
                )

                ai_response = ai_result["response"]
                session_name = ai_result.get("session_name", "New Chat")

            except Exception as e:
                logger.error(f"Gemini AI error: {str(e)}")
                raise GeminiServiceError(f"Failed to get AI response: {str(e)}")

            # Save anonymous AI response
            save_anonymous_message(
                anonymous_user_id=anonymous_user_id,
                session_id=session_id,
                role="assistant",
                content=ai_response,
                language=request.language
            )

            return StandardResponse(
                status="success",
                data={
                    "session_id": session_id,
                    "session_name": session_name,
                    "response": ai_response,
                    "language": request.language,
                    "message_count": len(conversation_history) + 2,
                    "is_new_session": is_new_session,
                    "user_type": "anonymous",
                    "anonymous_user_id": anonymous_user_id,
                    "personalized": False,
                    "login_prompt": "Login with Google to get personalized farming advice and save your chats!"
                },
                message="Chat response generated successfully (anonymous)",
                timestamp=datetime.now(timezone.utc).isoformat()
            )

    except (GeminiServiceError, DatabaseServiceError):
        raise
    except Exception as e:
        logger.error(f"Unexpected error in universal chat endpoint: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to process chat request"
        )


@app.post("/api/v1/chat/stream/universal")
async def universal_chat_stream_endpoint(
        request: UniversalChatRequest,
        authorization: Optional[str] = Header(None, alias="Authorization")
):
    """Universal streaming chat endpoint for both authenticated and anonymous users."""
    try:
        from gemini_utils import stream_chat_with_gemini

        # Determine if user is authenticated
        authenticated_user_id = get_optional_user_id(authorization)

        async def generate_stream():
            try:
                if authenticated_user_id:
                    # Authenticated user flow
                    user_context = get_user_context_for_chat(authenticated_user_id)

                    if not request.session_id:
                        session_id = create_new_session(authenticated_user_id, request.language)
                        is_new_session = True
                    else:
                        session_id = request.session_id
                        is_new_session = False

                    conversation_history = fetch_session_history(authenticated_user_id, session_id, limit=20)

                    save_success = save_message(
                        user_id=authenticated_user_id,
                        session_id=session_id,
                        role="user",
                        content=request.prompt,
                        language=request.language
                    )

                    if not save_success:
                        raise DatabaseServiceError("Failed to save user message")

                    auto_update_session_name(authenticated_user_id, session_id, request.prompt)

                    # Send initial metadata
                    initial_data = {
                        "type": "start",
                        "session_id": session_id,
                        "is_new_session": is_new_session,
                        "user_type": "authenticated",
                        "personalized": True
                    }
                    yield f"data: {json.dumps(initial_data)}\n\n"

                    personalized_prompt = f"{user_context}\n\nUser Query: {request.prompt}"

                    full_response = ""
                    session_name = "New Chat"
                    session_name_sent = False

                    for chunk_data in stream_chat_with_gemini(
                            session_id=session_id,
                            prompt=personalized_prompt,
                            language=request.language,
                            conversation_history=conversation_history,
                            is_first_message=is_new_session
                    ):
                        if "chunk" in chunk_data:
                            chunk_response = {
                                "type": "chunk",
                                "content": chunk_data["chunk"],
                                "session_id": session_id
                            }
                            yield f"data: {json.dumps(chunk_response)}\n\n"

                        elif "session_name" in chunk_data and is_new_session and not session_name_sent:
                            session_name = chunk_data["session_name"]
                            if session_name != "New Chat":
                                update_session_name(authenticated_user_id, session_id, session_name)

                            name_response = {
                                "type": "metadata",
                                "session_name": session_name,
                                "session_id": session_id
                            }
                            yield f"data: {json.dumps(name_response)}\n\n"
                            session_name_sent = True

                        elif "full_response" in chunk_data:
                            full_response = chunk_data["full_response"]
                            if is_new_session and not session_name_sent:
                                session_name = chunk_data.get("session_name", "New Chat")

                    if full_response:
                        save_message(
                            user_id=authenticated_user_id,
                            session_id=session_id,
                            role="assistant",
                            content=full_response,
                            language=request.language
                        )

                    completion_data = {
                        "type": "complete",
                        "session_id": session_id,
                        "session_name": session_name,
                        "message_count": len(conversation_history) + 2,
                        "user_type": "authenticated",
                        "personalized": True
                    }
                    yield f"data: {json.dumps(completion_data)}\n\n"

                else:
                    # Anonymous user flow
                    anonymous_user_id = request.anonymous_user_id or generate_anonymous_user_id()

                    if not request.session_id:
                        session_id = create_anonymous_session(anonymous_user_id, request.language)
                        is_new_session = True
                    else:
                        session_id = request.session_id
                        is_new_session = False

                    conversation_history = fetch_anonymous_session_history(anonymous_user_id, session_id, limit=20)

                    save_success = save_anonymous_message(
                        anonymous_user_id=anonymous_user_id,
                        session_id=session_id,
                        role="user",
                        content=request.prompt,
                        language=request.language
                    )

                    if not save_success:
                        raise DatabaseServiceError("Failed to save anonymous message")

                    # Send initial metadata
                    initial_data = {
                        "type": "start",
                        "session_id": session_id,
                        "is_new_session": is_new_session,
                        "user_type": "anonymous",
                        "anonymous_user_id": anonymous_user_id,
                        "personalized": False,
                        "login_prompt": "Login with Google to get personalized farming advice!"
                    }
                    yield f"data: {json.dumps(initial_data)}\n\n"

                    full_response = ""
                    session_name = "New Chat"

                    for chunk_data in stream_chat_with_gemini(
                            session_id=session_id,
                            prompt=request.prompt,  # No personalization
                            language=request.language,
                            conversation_history=conversation_history,
                            is_first_message=is_new_session
                    ):
                        if "chunk" in chunk_data:
                            chunk_response = {
                                "type": "chunk",
                                "content": chunk_data["chunk"],
                                "session_id": session_id
                            }
                            yield f"data: {json.dumps(chunk_response)}\n\n"

                        elif "full_response" in chunk_data:
                            full_response = chunk_data["full_response"]
                            session_name = chunk_data.get("session_name", "New Chat")

                    if full_response:
                        save_anonymous_message(
                            anonymous_user_id=anonymous_user_id,
                            session_id=session_id,
                            role="assistant",
                            content=full_response,
                            language=request.language
                        )

                    completion_data = {
                        "type": "complete",
                        "session_id": session_id,
                        "session_name": session_name,
                        "message_count": len(conversation_history) + 2,
                        "user_type": "anonymous",
                        "anonymous_user_id": anonymous_user_id,
                        "personalized": False
                    }
                    yield f"data: {json.dumps(completion_data)}\n\n"

                yield "data: {\"type\": \"end\"}\n\n"

            except Exception as e:
                logger.error(f"Error in universal stream generation: {str(e)}")
                error_data = {
                    "type": "error",
                    "message": "Stream interrupted",
                    "error": str(e)
                }
                yield f"data: {json.dumps(error_data)}\n\n"

        return StreamingResponse(
            generate_stream(),
            media_type="text/plain",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "Access-Control-Allow-Origin": "*",
                "Access-Control-Allow-Headers": "*",
                "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
                "X-Accel-Buffering": "no",
            }
        )

    except Exception as e:
        logger.error(f"Unexpected error in universal stream endpoint: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to process stream request"
        )


@app.get("/api/v1/sessions/universal/{user_identifier}", response_model=StandardResponse)
async def get_universal_sessions_endpoint(
        user_identifier: str,
        authorization: Optional[str] = Header(None, alias="Authorization"),
        limit: int = 20
):
    """Get sessions for both authenticated and anonymous users."""
    try:
        authenticated_user_id = get_optional_user_id(authorization)

        if authenticated_user_id and user_identifier == authenticated_user_id:
            # Get authenticated user sessions
            sessions = get_user_sessions(authenticated_user_id, limit)
            user_type = "authenticated"
        elif is_anonymous_user(user_identifier):
            # Get anonymous user sessions
            sessions = get_anonymous_user_sessions(user_identifier, limit)
            user_type = "anonymous"
        else:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access denied to user sessions"
            )

        return StandardResponse(
            status="success",
            data={
                "sessions": sessions,
                "user_type": user_type,
                "user_identifier": user_identifier,
                "total_returned": len(sessions),
                "limit": limit
            },
            message="Sessions retrieved successfully",
            timestamp=datetime.now(timezone.utc).isoformat()
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting universal sessions: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve sessions"
        )


# Authentication endpoints
@app.post("/auth/google-login", response_model=StandardResponse)
async def google_login_endpoint(request: GoogleLoginRequest):
    """Authenticate user with Google ID token and return permanent JWT access token."""
    try:
        # Verify Google ID token
        google_user_info = verify_google_token(request.id_token)

        # Create or get user from database
        try:
            user_data = create_or_get_user(google_user_info)
        except Exception as e:
            logger.error(f"Database error during user creation: {str(e)}")
            raise DatabaseServiceError(f"Failed to create/get user: {str(e)}")

        # Create permanent JWT access token
        token_data = {
            "user_id": user_data["user_id"],
            "email": user_data["email"],
            "name": user_data.get("name", "")
        }

        access_token = create_permanent_token(token_data)

        return StandardResponse(
            status="success",
            data=AuthTokenResponse(
                access_token=access_token,
                token_type="bearer",
                user_id=user_data["user_id"],
                email=user_data["email"],
                name=user_data.get("name", ""),
                is_profile_complete=user_data.get("is_profile_complete", False)
            ).dict(),
            message="Successfully authenticated with Google",
            timestamp=datetime.now(timezone.utc).isoformat()
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Unexpected error in Google login: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Authentication failed"
        )


@app.post("/auth/migrate-chats", response_model=StandardResponse)
async def migrate_anonymous_chats_endpoint(
        request: MigrationRequest,
        current_user_id: str = Depends(get_current_user_id)
):
    """Migrate anonymous chat sessions to authenticated user account."""
    try:
        migrated_count = migrate_anonymous_chats_to_user(
            request.anonymous_user_id,
            current_user_id
        )

        return StandardResponse(
            status="success",
            data={
                "migrated_sessions": migrated_count,
                "anonymous_user_id": request.anonymous_user_id,
                "authenticated_user_id": current_user_id
            },
            message=f"Successfully migrated {migrated_count} chat sessions",
            timestamp=datetime.now(timezone.utc).isoformat()
        )

    except Exception as e:
        logger.error(f"Error migrating anonymous chats: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to migrate chat sessions"
        )


@app.post("/users/setup", response_model=StandardResponse)
async def setup_user_profile_endpoint(
        profile_request: UserProfileSetupRequest,
        current_user_id: str = Depends(get_current_user_id)
):
    """Setup user profile after first login."""
    try:
        profile_data = profile_request.dict()
        success = update_user_profile(current_user_id, profile_data)

        if not success:
            raise DatabaseServiceError("Failed to update user profile")

        updated_profile = get_user_profile(current_user_id)
        if not updated_profile:
            raise DatabaseServiceError("Failed to retrieve updated profile")

        return StandardResponse(
            status="success",
            data={
                "user_profile": UserProfileResponse(**updated_profile).dict(),
                "message": "Profile setup completed successfully"
            },
            message="User profile updated successfully",
            timestamp=datetime.now(timezone.utc).isoformat()
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error setting up user profile: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to setup user profile"
        )


@app.get("/users/me", response_model=StandardResponse)
async def get_current_user_endpoint(current_user_id: str = Depends(get_current_user_id)):
    """Get current user's profile information."""
    try:
        user_profile = get_user_profile(current_user_id)

        if not user_profile:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="User profile not found"
            )

        return StandardResponse(
            status="success",
            data=UserProfileResponse(**user_profile).dict(),
            message="User profile retrieved successfully",
            timestamp=datetime.now(timezone.utc).isoformat()
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting user profile: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve user profile"
        )


@app.put("/users/profile", response_model=StandardResponse)
async def update_user_profile_endpoint(
        profile_request: UserProfileSetupRequest,
        current_user_id: str = Depends(get_current_user_id)
):
    """Update user profile information."""
    try:
        profile_data = profile_request.dict()
        success = update_user_profile(current_user_id, profile_data)

        if not success:
            raise DatabaseServiceError("Failed to update user profile")

        updated_profile = get_user_profile(current_user_id)
        if not updated_profile:
            raise DatabaseServiceError("Failed to retrieve updated profile")

        return StandardResponse(
            status="success",
            data=UserProfileResponse(**updated_profile).dict(),
            message="User profile updated successfully",
            timestamp=datetime.now(timezone.utc).isoformat()
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error updating user profile: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to update user profile"
        )


@app.delete("/users/account", response_model=StandardResponse)
async def delete_user_account_endpoint(current_user_id: str = Depends(get_current_user_id)):
    """Delete current user's account and all associated data."""
    try:
        success = delete_user_account(current_user_id)

        if not success:
            raise DatabaseServiceError("Failed to delete user account")

        return StandardResponse(
            status="success",
            data={"user_id": current_user_id, "deleted": True},
            message="User account deleted successfully",
            timestamp=datetime.now(timezone.utc).isoformat()
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting user account: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to delete user account"
        )

if __name__ == "__main__":
    # Load environment variables
    from dotenv import load_dotenv

    load_dotenv()

    # Run the application
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,  # Set to False in production
        log_level="info"
    )