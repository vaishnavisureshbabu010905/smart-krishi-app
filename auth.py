from google.oauth2 import id_token
from google.auth.transport import requests
from fastapi import HTTPException, Depends, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
import jwt
import os
import logging
from datetime import datetime, timezone, timedelta
from typing import Optional, Dict, Any, Union
from pydantic import BaseModel, validator
import secrets
import uuid

# Configure logging
logger = logging.getLogger(__name__)

# JWT Configuration
SECRET_KEY = os.getenv("JWT_SECRET_KEY", secrets.token_urlsafe(32))
ALGORITHM = "HS256"

# Google OAuth Configuration
GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID")

# Security scheme for JWT
security = HTTPBearer()


class GoogleLoginRequest(BaseModel):
    id_token: str

    @validator('id_token')
    def validate_token(cls, v):
        if not v or len(v.strip()) == 0:
            raise ValueError('id_token cannot be empty')
        return v.strip()


class AnonymousChatRequest(BaseModel):
    """Request model for anonymous chat sessions"""
    anonymous_user_id: Optional[str] = None
    prompt: str
    language: str = "English"
    session_id: Optional[str] = None

    @validator('prompt')
    def validate_prompt(cls, v):
        if not v or len(v.strip()) == 0:
            raise ValueError('prompt cannot be empty')
        if len(v) > 10000:
            raise ValueError('prompt too long (max 10000 characters)')
        return v.strip()

    @validator('anonymous_user_id', pre=True, always=True)
    def generate_anonymous_id(cls, v):
        if not v:
            return f"anon_{uuid.uuid4().hex[:12]}"
        return v.strip()


class MigrationRequest(BaseModel):
    """Request model for migrating anonymous chats to authenticated user"""
    anonymous_user_id: str

    @validator('anonymous_user_id')
    def validate_anonymous_id(cls, v):
        if not v or len(v.strip()) == 0:
            raise ValueError('anonymous_user_id cannot be empty')
        return v.strip()


class UserProfileSetupRequest(BaseModel):
    preferred_language: str = "English"
    crops_cultivated: list[str] = []
    location: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    land_size: Optional[float] = None
    land_size_unit: str = "acres"
    farming_experience: Optional[str] = None
    farming_type: Optional[str] = None
    additional_info: Optional[Dict[str, Any]] = None

    @validator('crops_cultivated')
    def validate_crops(cls, v):
        if isinstance(v, list):
            return [crop.strip() for crop in v if crop.strip()]
        return []

    @validator('land_size')
    def validate_land_size(cls, v):
        if v is not None and v <= 0:
            raise ValueError('Land size must be positive')
        return v


class UserProfileResponse(BaseModel):
    user_id: str
    email: str
    name: str
    picture: Optional[str] = None
    preferred_language: str
    crops_cultivated: list[str]
    location: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    land_size: Optional[float] = None
    land_size_unit: str
    farming_experience: Optional[str] = None
    farming_type: Optional[str] = None
    additional_info: Optional[Dict[str, Any]] = None
    is_profile_complete: bool
    created_at: str
    updated_at: str


class AuthTokenResponse(BaseModel):
    access_token: str
    token_type: str
    user_id: str
    email: str
    name: str
    is_profile_complete: bool


def verify_google_token(token: str) -> Dict[str, Any]:
    """Verify Google ID token and return user information."""
    try:
        if not GOOGLE_CLIENT_ID:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Google Client ID not configured"
            )

        idinfo = id_token.verify_oauth2_token(
            token,
            requests.Request(),
            GOOGLE_CLIENT_ID
        )

        if idinfo['iss'] not in ['accounts.google.com', 'https://accounts.google.com']:
            raise ValueError('Wrong issuer.')

        user_info = {
            'google_id': idinfo['sub'],
            'email': idinfo.get('email'),
            'name': idinfo.get('name'),
            'picture': idinfo.get('picture'),
            'email_verified': idinfo.get('email_verified', False)
        }

        logger.info(f"Successfully verified Google token for user: {user_info['email']}")
        return user_info

    except ValueError as e:
        logger.error(f"Google token verification failed: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid Google token"
        )
    except Exception as e:
        logger.error(f"Error verifying Google token: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token verification failed"
        )


def create_permanent_token(data: dict) -> str:
    """Create permanent JWT access token (no expiration)."""
    to_encode = data.copy()
    to_encode.update({"iat": datetime.now(timezone.utc).timestamp()})
    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    return encoded_jwt


def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security)) -> Dict[str, Any]:
    """Verify JWT token and return user data."""
    try:
        payload = jwt.decode(credentials.credentials, SECRET_KEY, algorithms=[ALGORITHM])

        user_id = payload.get("user_id")
        if user_id is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid token payload"
            )

        return payload

    except jwt.JWTError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token"
        )


def get_current_user_id(token_data: dict = Depends(verify_token)) -> str:
    """Extract user ID from verified token."""
    return token_data.get("user_id")


def get_optional_user_id(authorization: Optional[str] = None) -> Optional[str]:
    """Extract user ID from token if provided, otherwise return None."""
    if not authorization or not authorization.startswith("Bearer "):
        return None

    try:
        token = authorization.split(" ")[1]
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        return payload.get("user_id")
    except jwt.JWTError:
        return None


def generate_anonymous_user_id() -> str:
    """Generate a unique anonymous user ID."""
    return f"anon_{uuid.uuid4().hex[:12]}"


def is_anonymous_user(user_id: str) -> bool:
    """Check if user ID belongs to an anonymous user."""
    return user_id.startswith("anon_")


def get_user_context_for_ai(user_profile: Dict[str, Any]) -> str:
    """Generate context string for AI chat based on user profile."""
    context_parts = []

    if user_profile.get('crops_cultivated'):
        crops = ', '.join(user_profile['crops_cultivated'])
        context_parts.append(f"User grows: {crops}")

    if user_profile.get('farming_experience'):
        context_parts.append(f"Farming experience: {user_profile['farming_experience']}")

    if user_profile.get('farming_type'):
        context_parts.append(f"Farming type: {user_profile['farming_type']}")

    if user_profile.get('land_size') and user_profile.get('land_size_unit'):
        context_parts.append(f"Farm size: {user_profile['land_size']} {user_profile['land_size_unit']}")

    if user_profile.get('location'):
        context_parts.append(f"Location: {user_profile['location']}")

    if user_profile.get('preferred_language', 'English') != 'English':
        context_parts.append(f"Preferred language: {user_profile['preferred_language']}")

    if context_parts:
        context = "User farming context: " + "; ".join(
            context_parts) + ". Please provide personalized farming advice based on this context."
    else:
        context = "User context not available. Provide general farming advice."

    return context