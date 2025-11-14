from google.cloud import firestore
from google.cloud.firestore_v1 import Client
import os
import uuid
import logging
from datetime import datetime, timezone, timedelta
from typing import List, Dict, Optional, Any
import json

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Singleton pattern for Firestore client
_firestore_client: Optional[Client] = None


def get_firestore_client() -> Client:
    """
    Initialize and return Firestore client using singleton pattern.

    Returns:
        firestore.Client: Initialized Firestore client

    Raises:
        Exception: If client initialization fails
    """
    global _firestore_client

    if _firestore_client is None:
        try:
            # Get project ID from environment
            project_id = os.getenv('GOOGLE_CLOUD_PROJECT_ID')
            if not project_id:
                raise ValueError("GOOGLE_CLOUD_PROJECT_ID environment variable is not set")

            # Get credentials path from environment
            credentials_path = os.getenv('FIRESTORE_CREDENTIALS_PATH')
            if credentials_path and os.path.exists(credentials_path):
                os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = credentials_path
                logger.info(f"Using credentials from: {credentials_path}")

            # Initialize Firestore client
            _firestore_client = firestore.Client(project=project_id)
            logger.info(f"Firestore client initialized for project: {project_id}")

        except Exception as e:
            logger.error(f"Failed to initialize Firestore client: {str(e)}")
            raise

    return _firestore_client


def create_new_session(user_id: str, initial_language: str = "English") -> str:
    """
    Create a new chat session for a user with improved error handling.
    """
    try:
        db = get_firestore_client()
        session_id = str(uuid.uuid4())
        timestamp = datetime.now(timezone.utc)

        # Create session document with better defaults
        session_data = {
            'created_at': timestamp,
            'updated_at': timestamp,
            'message_count': 0,
            'language': initial_language,
            'status': 'active',
            'session_name': 'New Chat',
            'manually_renamed': False,  # Track if user manually renamed
            'last_message': '',
            'last_message_role': '',
            'version': '1.0'
        }

        # Save session to Firestore with transaction for safety
        @firestore.transactional
        def create_session_transaction(transaction, session_ref, session_data):
            transaction.set(session_ref, session_data)
            return True

        session_ref = db.collection('users').document(user_id).collection('sessions').document(session_id)
        transaction = db.transaction()
        create_session_transaction(transaction, session_ref, session_data)

        logger.info(f"New session created: {session_id} for user: {user_id}")
        return session_id

    except Exception as e:
        logger.error(f"Error creating session for user {user_id}: {str(e)}")
        raise Exception(f"Failed to create session: {str(e)}")


def save_message(
        user_id: str,
        session_id: str,
        role: str,
        content: str,
        language: str = "English"
) -> bool:
    """
    Save a message to Firestore and update session metadata.

    Args:
        user_id (str): Unique user identifier
        session_id (str): Session identifier
        role (str): Message role ("user" or "assistant")
        content (str): Message content
        language (str): Language of the message

    Returns:
        bool: True if successful, False otherwise
    """
    try:
        db = get_firestore_client()
        timestamp = datetime.now(timezone.utc)
        message_id = str(uuid.uuid4())

        # Prepare message data
        message_data = {
            'role': role,
            'content': content,
            'timestamp': timestamp,
            'language': language,
            'message_id': message_id
        }

        # Save message to messages subcollection
        message_ref = (db.collection('users')
                       .document(user_id)
                       .collection('sessions')
                       .document(session_id)
                       .collection('messages')
                       .document(message_id))

        message_ref.set(message_data)

        # Update session metadata
        session_ref = (db.collection('users')
                       .document(user_id)
                       .collection('sessions')
                       .document(session_id))

        # Use transaction to ensure atomic updates
        @firestore.transactional
        def update_session(transaction, session_ref):
            session_doc = session_ref.get(transaction=transaction)
            if session_doc.exists:
                current_count = session_doc.get('message_count') or 0
                transaction.update(session_ref, {
                    'updated_at': timestamp,
                    'message_count': current_count + 1,
                    'last_message': content[:100] + '...' if len(content) > 100 else content,
                    'last_message_role': role
                })

        transaction = db.transaction()
        update_session(transaction, session_ref)

        logger.info(f"Message saved for session {session_id}, role: {role}")
        return True

    except Exception as e:
        logger.error(f"Error saving message for session {session_id}: {str(e)}")
        return False


def fetch_session_history(user_id: str, session_id: str, limit: int = 50) -> List[Dict[str, Any]]:
    """
    Retrieve conversation history for a specific session.

    Args:
        user_id (str): Unique user identifier
        session_id (str): Session identifier
        limit (int): Maximum number of messages to retrieve

    Returns:
        list: List of message objects ordered by timestamp
    """
    try:
        db = get_firestore_client()

        # Query messages collection
        messages_ref = (db.collection('users')
                        .document(user_id)
                        .collection('sessions')
                        .document(session_id)
                        .collection('messages')
                        .order_by('timestamp')
                        .limit(limit))

        messages = messages_ref.stream()

        history = []
        for msg in messages:
            msg_data = msg.to_dict()
            history.append({
                'role': msg_data.get('role', ''),
                'content': msg_data.get('content', ''),
                'timestamp': msg_data.get('timestamp', ''),
                'language': msg_data.get('language', 'English'),
                'message_id': msg_data.get('message_id', '')
            })

        logger.info(f"Retrieved {len(history)} messages for session {session_id}")
        return history

    except Exception as e:
        logger.error(f"Error fetching session history for {session_id}: {str(e)}")
        return []


def save_file_analysis(user_id: str, file_name: str, file_type: str, analysis: Dict[str, Any]) -> str:
    """
    Save file processing results to Firestore.

    Args:
        user_id (str): Unique user identifier
        file_name (str): Original filename
        file_type (str): MIME type of the file
        analysis (dict): Analysis results from Gemini

    Returns:
        str: Unique file ID
    """
    try:
        db = get_firestore_client()
        file_id = str(uuid.uuid4())
        timestamp = datetime.now(timezone.utc)

        # Prepare file data
        file_data = {
            'file_id': file_id,
            'file_name': file_name,
            'file_type': file_type,
            'uploaded_at': timestamp,
            'analysis': analysis,
            'status': 'processed'
        }

        # Save to files collection
        file_ref = (db.collection('users')
                    .document(user_id)
                    .collection('files')
                    .document(file_id))

        file_ref.set(file_data)

        logger.info(f"File analysis saved: {file_id} for file: {file_name}")
        return file_id

    except Exception as e:
        logger.error(f"Error saving file analysis for {file_name}: {str(e)}")
        raise


def get_user_sessions(user_id: str, limit: int = 20) -> List[Dict[str, Any]]:
    """
    Retrieve user's recent chat sessions with metadata.

    Args:
        user_id (str): Unique user identifier
        limit (int): Maximum number of sessions to retrieve

    Returns:
        list: List of session summaries
    """
    try:
        db = get_firestore_client()

        # Query sessions collection
        sessions_ref = (db.collection('users')
                        .document(user_id)
                        .collection('sessions')
                        .order_by('updated_at', direction=firestore.Query.DESCENDING)
                        .limit(limit))

        sessions = sessions_ref.stream()

        session_list = []
        for session in sessions:
            session_data = session.to_dict()
            session_summary = {
                'session_id': session.id,
                'session_name': session_data.get('session_name', 'Unnamed Chat'),
                'created_at': session_data.get('created_at', ''),
                'updated_at': session_data.get('updated_at', ''),
                'message_count': session_data.get('message_count', 0),
                'language': session_data.get('language', 'English'),
                'last_message': session_data.get('last_message', ''),
                'last_message_role': session_data.get('last_message_role', ''),
                'status': session_data.get('status', 'active')
            }
            session_list.append(session_summary)

        logger.info(f"Retrieved {len(session_list)} sessions for user {user_id}")
        return session_list

    except Exception as e:
        logger.error(f"Error fetching sessions for user {user_id}: {str(e)}")
        return []


def delete_session(user_id: str, session_id: str) -> bool:
    """
    Delete a chat session and all its messages.

    Args:
        user_id (str): Unique user identifier
        session_id (str): Session identifier to delete

    Returns:
        bool: True if successful, False otherwise
    """
    try:
        db = get_firestore_client()

        # Delete all messages in the session first
        messages_ref = (db.collection('users')
                        .document(user_id)
                        .collection('sessions')
                        .document(session_id)
                        .collection('messages'))

        # Get all messages
        messages = messages_ref.stream()

        # Delete messages in batches
        batch = db.batch()
        delete_count = 0

        for message in messages:
            batch.delete(message.reference)
            delete_count += 1

            # Commit batch every 500 operations (Firestore limit)
            if delete_count % 500 == 0:
                batch.commit()
                batch = db.batch()

        # Commit remaining operations
        if delete_count % 500 != 0:
            batch.commit()

        # Delete the session document
        session_ref = (db.collection('users')
                       .document(user_id)
                       .collection('sessions')
                       .document(session_id))

        session_ref.delete()

        logger.info(f"Session {session_id} deleted successfully with {delete_count} messages")
        return True

    except Exception as e:
        logger.error(f"Error deleting session {session_id}: {str(e)}")
        return False


def get_user_files(user_id: str, limit: int = 20) -> List[Dict[str, Any]]:
    """
    Retrieve user's processed files.

    Args:
        user_id (str): Unique user identifier
        limit (int): Maximum number of files to retrieve

    Returns:
        list: List of file processing results
    """
    try:
        db = get_firestore_client()

        # Query files collection
        files_ref = (db.collection('users')
                     .document(user_id)
                     .collection('files')
                     .order_by('uploaded_at', direction=firestore.Query.DESCENDING)
                     .limit(limit))

        files = files_ref.stream()

        file_list = []
        for file_doc in files:
            file_data = file_doc.to_dict()
            file_summary = {
                'file_id': file_data.get('file_id', ''),
                'file_name': file_data.get('file_name', ''),
                'file_type': file_data.get('file_type', ''),
                'uploaded_at': file_data.get('uploaded_at', ''),
                'analysis': file_data.get('analysis', {}),
                'status': file_data.get('status', 'unknown')
            }
            file_list.append(file_summary)

        logger.info(f"Retrieved {len(file_list)} files for user {user_id}")
        return file_list

    except Exception as e:
        logger.error(f"Error fetching files for user {user_id}: {str(e)}")
        return []


def delete_user_file(user_id: str, file_id: str) -> bool:
    """
    Delete a user's processed file record.

    Args:
        user_id (str): Unique user identifier
        file_id (str): File identifier to delete

    Returns:
        bool: True if successful, False otherwise
    """
    try:
        db = get_firestore_client()

        file_ref = (db.collection('users')
                    .document(user_id)
                    .collection('files')
                    .document(file_id))

        file_ref.delete()

        logger.info(f"File {file_id} deleted successfully for user {user_id}")
        return True

    except Exception as e:
        logger.error(f"Error deleting file {file_id}: {str(e)}")
        return False


# Add/replace these functions in your database.py file

def update_session_name(user_id: str, session_id: str, session_name: str, force_update: bool = False) -> bool:
    """
    Update session name with better validation and control.

    Args:
        user_id (str): Unique user identifier
        session_id (str): Session identifier
        session_name (str): New session name
        force_update (bool): If True, update regardless of current name

    Returns:
        bool: True if successful, False otherwise
    """
    try:
        db = get_firestore_client()

        # Validate session name
        if not session_name or not session_name.strip():
            logger.warning("Empty session name provided, skipping update")
            return False

        # Clean and truncate session name
        clean_name = session_name.strip()[:50]  # Limit to 50 characters

        session_ref = (db.collection('users')
                       .document(user_id)
                       .collection('sessions')
                       .document(session_id))

        # Use transaction for atomic operation
        @firestore.transactional
        def update_name_transaction(transaction, session_ref, clean_name, force_update):
            session_doc = session_ref.get(transaction=transaction)

            if not session_doc.exists:
                logger.error(f"Session {session_id} does not exist")
                return False

            session_data = session_doc.to_dict()
            current_name = session_data.get('session_name', 'New Chat')

            # Only update if:
            # 1. Force update is enabled, OR
            # 2. Current name is "New Chat" (first time naming), OR
            # 3. Current name is empty/None
            should_update = (
                    force_update or
                    current_name == "New Chat" or
                    not current_name or
                    current_name.strip() == ""
            )

            if should_update:
                transaction.update(session_ref, {
                    'session_name': clean_name,
                    'updated_at': datetime.now(timezone.utc)
                })
                return True
            else:
                logger.info(f"Session name already set to '{current_name}', skipping update")
                return False

        transaction = db.transaction()
        success = update_name_transaction(transaction, session_ref, clean_name, force_update)

        if success:
            logger.info(f"Session name updated to: '{clean_name}' for session {session_id}")

        return success

    except Exception as e:
        logger.error(f"Error updating session name: {str(e)}")
        return False


def get_session_by_id(user_id: str, session_id: str) -> Optional[Dict[str, Any]]:
    """
    Get a specific session by ID with all its metadata.

    Args:
        user_id (str): Unique user identifier
        session_id (str): Session identifier

    Returns:
        dict: Session data or None if not found
    """
    try:
        db = get_firestore_client()

        session_ref = (db.collection('users')
                       .document(user_id)
                       .collection('sessions')
                       .document(session_id))

        session_doc = session_ref.get()

        if not session_doc.exists:
            logger.warning(f"Session {session_id} not found for user {user_id}")
            return None

        session_data = session_doc.to_dict()
        session_data['session_id'] = session_id  # Add the ID to the data

        return session_data

    except Exception as e:
        logger.error(f"Error getting session {session_id}: {str(e)}")
        return None


def verify_session_ownership(user_id: str, session_id: str) -> bool:
    """
    Verify that a session belongs to a specific user.

    Args:
        user_id (str): Unique user identifier
        session_id (str): Session identifier

    Returns:
        bool: True if session exists and belongs to user
    """
    try:
        session_data = get_session_by_id(user_id, session_id)
        return session_data is not None

    except Exception as e:
        logger.error(f"Error verifying session ownership: {str(e)}")
        return False


def create_new_session(user_id: str, initial_language: str = "English") -> str:
    """
    Create a new chat session for a user with improved error handling.
    """
    try:
        db = get_firestore_client()
        session_id = str(uuid.uuid4())
        timestamp = datetime.now(timezone.utc)

        # Create session document with better defaults
        session_data = {
            'created_at': timestamp,
            'updated_at': timestamp,
            'message_count': 0,
            'language': initial_language,
            'status': 'active',
            'session_name': 'New Chat',  # This will be updated on first message
            'last_message': '',
            'last_message_role': '',
            'version': '1.0'  # For future schema migrations
        }

        # Save session to Firestore with transaction for safety
        @firestore.transactional
        def create_session_transaction(transaction, session_ref, session_data):
            transaction.set(session_ref, session_data)
            return True

        session_ref = db.collection('users').document(user_id).collection('sessions').document(session_id)
        transaction = db.transaction()
        create_session_transaction(transaction, session_ref, session_data)

        logger.info(f"New session created: {session_id} for user: {user_id}")
        return session_id

    except Exception as e:
        logger.error(f"Error creating session for user {user_id}: {str(e)}")
        raise Exception(f"Failed to create session: {str(e)}")


# Also add this utility function for debugging session name issues
def debug_session_name_flow(user_id: str, session_id: str) -> Dict[str, Any]:
    """
    Debug function to trace session name update issues.
    """
    try:
        db = get_firestore_client()
        session_ref = (db.collection('users')
                       .document(user_id)
                       .collection('sessions')
                       .document(session_id))

        session_doc = session_ref.get()
        if not session_doc.exists:
            return {"error": "Session not found"}

        session_data = session_doc.to_dict()

        debug_info = {
            "session_exists": True,
            "current_name": session_data.get('session_name'),
            "message_count": session_data.get('message_count', 0),
            "created_at": session_data.get('created_at'),
            "updated_at": session_data.get('updated_at'),
            "is_new_session": session_data.get('message_count', 0) == 0,
            "should_allow_name_update": session_data.get('session_name') == 'New Chat'
        }

        return debug_info

    except Exception as e:
        return {"error": str(e)}


def auto_update_session_name(user_id: str, session_id: str, user_message: str) -> bool:
    """
    Automatically update session name based on user's latest message.
    Only updates if session wasn't manually renamed.

    Args:
        user_id (str): Unique user identifier
        session_id (str): Session identifier
        user_message (str): User's latest message to generate name from

    Returns:
        bool: True if updated, False if skipped
    """
    try:
        db = get_firestore_client()
        session_ref = (db.collection('users')
                       .document(user_id)
                       .collection('sessions')
                       .document(session_id))

        @firestore.transactional
        def update_name_transaction(transaction, session_ref, user_message):
            session_doc = session_ref.get(transaction=transaction)

            if not session_doc.exists:
                return False

            session_data = session_doc.to_dict()
            is_manually_renamed = session_data.get('manually_renamed', False)

            # Skip if user has manually renamed this session
            if is_manually_renamed:
                logger.info(f"Session {session_id} was manually renamed, skipping auto-update")
                return False

            # Generate session name from user message (truncated for brevity)
            clean_message = user_message.strip()[:30]
            new_name = f"Chat: {clean_message}..."

            # Update session name
            transaction.update(session_ref, {
                'session_name': new_name,
                'manually_renamed': False,  # Keep as auto-generated
                'updated_at': datetime.now(timezone.utc)
            })

            logger.info(f"Auto-updated session name to: '{new_name}'")
            return True

        transaction = db.transaction()
        return update_name_transaction(transaction, session_ref, user_message)

    except Exception as e:
        logger.error(f"Error auto-updating session name: {str(e)}")
        return False


# Add these functions to your database.py file

def create_or_get_user(google_user_info: Dict[str, Any]) -> Dict[str, Any]:
    """
    Create a new user or get existing user from Google authentication.

    Args:
        google_user_info: User information from Google OAuth

    Returns:
        dict: User data with profile information
    """
    try:
        db = get_firestore_client()
        user_id = google_user_info['google_id']

        user_ref = db.collection('users').document(user_id)
        user_doc = user_ref.get()

        timestamp = datetime.now(timezone.utc)

        if user_doc.exists:
            # Update existing user's basic info
            user_data = user_doc.to_dict()
            update_data = {
                'name': google_user_info.get('name', user_data.get('name', '')),
                'picture': google_user_info.get('picture', user_data.get('picture')),
                'last_login': timestamp,
                'updated_at': timestamp
            }
            user_ref.update(update_data)

            # Return existing user data
            user_data.update(update_data)
            user_data['user_id'] = user_id

            logger.info(f"Updated existing user: {user_data['email']}")
            return user_data
        else:
            # Create new user
            new_user_data = {
                'user_id': user_id,
                'google_id': user_id,
                'email': google_user_info['email'],
                'name': google_user_info.get('name', ''),
                'picture': google_user_info.get('picture'),
                'email_verified': google_user_info.get('email_verified', False),

                # Profile fields (empty for new users)
                'preferred_language': 'English',
                'crops_cultivated': [],
                'location': None,
                'latitude': None,
                'longitude': None,
                'land_size': None,
                'land_size_unit': 'acres',
                'farming_experience': None,
                'farming_type': None,
                'additional_info': None,

                # Status flags
                'is_profile_complete': False,
                'is_active': True,
                'created_at': timestamp,
                'updated_at': timestamp,
                'last_login': timestamp
            }

            user_ref.set(new_user_data)
            logger.info(f"Created new user: {new_user_data['email']}")
            return new_user_data

    except Exception as e:
        logger.error(f"Error creating/getting user: {str(e)}")
        raise Exception(f"Failed to create/get user: {str(e)}")


def create_anonymous_session(anonymous_user_id: str, initial_language: str = "English") -> str:
    """
    Create a new anonymous chat session that can later be migrated to a real user.
    Uses a separate collection for better performance at scale.

    Args:
        anonymous_user_id: Anonymous user identifier
        initial_language: Initial language preference

    Returns:
        str: Session ID
    """
    try:
        db = get_firestore_client()
        session_id = str(uuid.uuid4())
        timestamp = datetime.now(timezone.utc)

        # Store anonymous sessions in separate collection for better performance
        session_data = {
            'anonymous_user_id': anonymous_user_id,
            'session_id': session_id,
            'created_at': timestamp,
            'updated_at': timestamp,
            'message_count': 0,
            'language': initial_language,
            'status': 'active',
            'session_name': 'New Chat',
            'last_message': '',
            'last_message_role': '',
            'version': '1.0',
            'migrated_to_user': None  # Will be set when migrated
        }

        # Use anonymous_sessions collection for scalability
        session_ref = db.collection('anonymous_sessions').document(session_id)
        session_ref.set(session_data)

        logger.info(f"Anonymous session created: {session_id} for: {anonymous_user_id}")
        return session_id

    except Exception as e:
        logger.error(f"Error creating anonymous session: {str(e)}")
        raise Exception(f"Failed to create anonymous session: {str(e)}")


def save_anonymous_message(
        anonymous_user_id: str,
        session_id: str,
        role: str,
        content: str,
        language: str = "English"
) -> bool:
    """
    Save a message to an anonymous session.

    Args:
        anonymous_user_id: Anonymous user identifier
        session_id: Session identifier
        role: Message role ("user" or "assistant")
        content: Message content
        language: Language of the message

    Returns:
        bool: True if successful, False otherwise
    """
    try:
        db = get_firestore_client()
        timestamp = datetime.now(timezone.utc)
        message_id = str(uuid.uuid4())

        # Prepare message data
        message_data = {
            'role': role,
            'content': content,
            'timestamp': timestamp,
            'language': language,
            'message_id': message_id,
            'anonymous_user_id': anonymous_user_id
        }

        # Save to anonymous session messages
        message_ref = (db.collection('anonymous_sessions')
                       .document(session_id)
                       .collection('messages')
                       .document(message_id))

        message_ref.set(message_data)

        # Update session metadata
        session_ref = db.collection('anonymous_sessions').document(session_id)

        @firestore.transactional
        def update_session(transaction, session_ref):
            session_doc = session_ref.get(transaction=transaction)
            if session_doc.exists:
                current_count = session_doc.get('message_count') or 0
                transaction.update(session_ref, {
                    'updated_at': timestamp,
                    'message_count': current_count + 1,
                    'last_message': content[:100] + '...' if len(content) > 100 else content,
                    'last_message_role': role
                })

        transaction = db.transaction()
        update_session(transaction, session_ref)

        logger.info(f"Anonymous message saved for session {session_id}, role: {role}")
        return True

    except Exception as e:
        logger.error(f"Error saving anonymous message: {str(e)}")
        return False


def fetch_anonymous_session_history(anonymous_user_id: str, session_id: str, limit: int = 50) -> List[Dict[str, Any]]:
    """
    Retrieve conversation history for an anonymous session.

    Args:
        anonymous_user_id: Anonymous user identifier
        session_id: Session identifier
        limit: Maximum number of messages to retrieve

    Returns:
        list: List of message objects ordered by timestamp
    """
    try:
        db = get_firestore_client()

        # Query anonymous session messages
        messages_ref = (db.collection('anonymous_sessions')
                        .document(session_id)
                        .collection('messages')
                        .where('anonymous_user_id', '==', anonymous_user_id)
                        .order_by('timestamp')
                        .limit(limit))

        messages = messages_ref.stream()

        history = []
        for msg in messages:
            msg_data = msg.to_dict()
            history.append({
                'role': msg_data.get('role', ''),
                'content': msg_data.get('content', ''),
                'timestamp': msg_data.get('timestamp', ''),
                'language': msg_data.get('language', 'English'),
                'message_id': msg_data.get('message_id', '')
            })

        logger.info(f"Retrieved {len(history)} anonymous messages for session {session_id}")
        return history

    except Exception as e:
        logger.error(f"Error fetching anonymous session history: {str(e)}")
        return []


def get_anonymous_user_sessions(anonymous_user_id: str, limit: int = 20) -> List[Dict[str, Any]]:
    """
    Retrieve anonymous user's chat sessions.

    Args:
        anonymous_user_id: Anonymous user identifier
        limit: Maximum number of sessions to retrieve

    Returns:
        list: List of session summaries
    """
    try:
        db = get_firestore_client()

        sessions_ref = (db.collection('anonymous_sessions')
                        .where('anonymous_user_id', '==', anonymous_user_id)
                        .where('migrated_to_user', '==', None)  # Only non-migrated sessions
                        .order_by('updated_at', direction=firestore.Query.DESCENDING)
                        .limit(limit))

        sessions = sessions_ref.stream()

        session_list = []
        for session in sessions:
            session_data = session.to_dict()
            session_summary = {
                'session_id': session.id,
                'session_name': session_data.get('session_name', 'Unnamed Chat'),
                'created_at': session_data.get('created_at', ''),
                'updated_at': session_data.get('updated_at', ''),
                'message_count': session_data.get('message_count', 0),
                'language': session_data.get('language', 'English'),
                'last_message': session_data.get('last_message', ''),
                'last_message_role': session_data.get('last_message_role', ''),
                'status': session_data.get('status', 'active'),
                'is_anonymous': True
            }
            session_list.append(session_summary)

        logger.info(f"Retrieved {len(session_list)} anonymous sessions for {anonymous_user_id}")
        return session_list

    except Exception as e:
        logger.error(f"Error fetching anonymous sessions: {str(e)}")
        return []


def migrate_anonymous_chats_to_user(anonymous_user_id: str, authenticated_user_id: str) -> int:
    """
    Migrate all anonymous chat sessions to an authenticated user account.
    This operation is designed to handle millions of users efficiently.

    Args:
        anonymous_user_id: Anonymous user identifier
        authenticated_user_id: Authenticated user identifier

    Returns:
        int: Number of sessions migrated
    """
    try:
        db = get_firestore_client()
        migrated_count = 0

        # Get all anonymous sessions for this user
        anonymous_sessions_ref = (db.collection('anonymous_sessions')
                                  .where('anonymous_user_id', '==', anonymous_user_id)
                                  .where('migrated_to_user', '==', None))

        sessions = anonymous_sessions_ref.stream()

        # Process in batches for better performance
        batch_size = 500
        current_batch = db.batch()
        operations_in_batch = 0

        for session_doc in sessions:
            session_id = session_doc.id
            session_data = session_doc.to_dict()

            # Create new session under authenticated user
            new_session_ref = (db.collection('users')
                               .document(authenticated_user_id)
                               .collection('sessions')
                               .document(session_id))

            # Migrate session data
            migrated_session_data = session_data.copy()
            migrated_session_data['migrated_from_anonymous'] = anonymous_user_id
            migrated_session_data['migrated_at'] = datetime.now(timezone.utc)
            del migrated_session_data['anonymous_user_id']  # Remove anonymous reference

            current_batch.set(new_session_ref, migrated_session_data)
            operations_in_batch += 1

            # Mark original as migrated
            current_batch.update(session_doc.reference, {
                'migrated_to_user': authenticated_user_id,
                'migrated_at': datetime.now(timezone.utc)
            })
            operations_in_batch += 1

            # Migrate messages
            messages_ref = session_doc.reference.collection('messages')
            messages = messages_ref.stream()

            for message_doc in messages:
                message_data = message_doc.to_dict()

                # Create message under authenticated user session
                new_message_ref = (new_session_ref
                                   .collection('messages')
                                   .document(message_doc.id))

                # Update message data
                message_data['migrated_from_anonymous'] = anonymous_user_id
                if 'anonymous_user_id' in message_data:
                    del message_data['anonymous_user_id']

                current_batch.set(new_message_ref, message_data)
                operations_in_batch += 1

                # Commit batch if it gets too large
                if operations_in_batch >= batch_size:
                    current_batch.commit()
                    current_batch = db.batch()
                    operations_in_batch = 0

            migrated_count += 1

        # Commit remaining operations
        if operations_in_batch > 0:
            current_batch.commit()

        logger.info(f"Migrated {migrated_count} sessions from {anonymous_user_id} to {authenticated_user_id}")
        return migrated_count

    except Exception as e:
        logger.error(f"Error migrating anonymous chats: {str(e)}")
        return 0


def cleanup_old_anonymous_sessions(days_old: int = 90) -> int:
    """
    Clean up old anonymous sessions to manage database size.
    This should be run periodically as a background job.

    Args:
        days_old: Delete sessions older than this many days

    Returns:
        int: Number of sessions cleaned up
    """
    try:
        db = get_firestore_client()
        cleanup_date = datetime.now(timezone.utc) - timedelta(days=days_old)

        # Find old anonymous sessions
        old_sessions_ref = (db.collection('anonymous_sessions')
                            .where('created_at', '<', cleanup_date)
                            .where('migrated_to_user', '==', None))  # Only clean non-migrated

        sessions = old_sessions_ref.stream()

        cleaned_count = 0
        batch = db.batch()
        operations = 0

        for session_doc in sessions:
            # Delete all messages in the session
            messages_ref = session_doc.reference.collection('messages')
            messages = messages_ref.stream()

            for message_doc in messages:
                batch.delete(message_doc.reference)
                operations += 1

                if operations >= 500:
                    batch.commit()
                    batch = db.batch()
                    operations = 0

            # Delete the session
            batch.delete(session_doc.reference)
            operations += 1
            cleaned_count += 1

            if operations >= 500:
                batch.commit()
                batch = db.batch()
                operations = 0

        # Commit remaining operations
        if operations > 0:
            batch.commit()

        logger.info(f"Cleaned up {cleaned_count} old anonymous sessions")
        return cleaned_count

    except Exception as e:
        logger.error(f"Error cleaning up anonymous sessions: {str(e)}")
        return 0


def create_or_get_user(google_user_info: Dict[str, Any]) -> Dict[str, Any]:
    """
    Create a new user or get existing user from Google authentication.

    Args:
        google_user_info: User information from Google OAuth

    Returns:
        dict: User data with profile information
    """
    try:
        db = get_firestore_client()
        user_id = google_user_info['google_id']

        user_ref = db.collection('users').document(user_id)
        user_doc = user_ref.get()

        timestamp = datetime.now(timezone.utc)

        if user_doc.exists:
            # Update existing user's basic info
            user_data = user_doc.to_dict()
            update_data = {
                'name': google_user_info.get('name', user_data.get('name', '')),
                'picture': google_user_info.get('picture', user_data.get('picture')),
                'last_login': timestamp,
                'updated_at': timestamp
            }
            user_ref.update(update_data)

            # Return existing user data
            user_data.update(update_data)
            user_data['user_id'] = user_id

            logger.info(f"Updated existing user: {user_data['email']}")
            return user_data
        else:
            # Create new user
            new_user_data = {
                'user_id': user_id,
                'google_id': user_id,
                'email': google_user_info['email'],
                'name': google_user_info.get('name', ''),
                'picture': google_user_info.get('picture'),
                'email_verified': google_user_info.get('email_verified', False),

                # Profile fields (empty for new users)
                'preferred_language': 'English',
                'crops_cultivated': [],
                'location': None,
                'latitude': None,
                'longitude': None,
                'land_size': None,
                'land_size_unit': 'acres',
                'farming_experience': None,
                'farming_type': None,
                'additional_info': None,

                # Status flags
                'is_profile_complete': False,
                'is_active': True,
                'created_at': timestamp,
                'updated_at': timestamp,
                'last_login': timestamp
            }

            user_ref.set(new_user_data)
            logger.info(f"Created new user: {new_user_data['email']}")
            return new_user_data

    except Exception as e:
        logger.error(f"Error creating/getting user: {str(e)}")
        raise Exception(f"Failed to create/get user: {str(e)}")


def get_user_profile(user_id: str) -> Optional[Dict[str, Any]]:
    """
    Get user profile by user ID.

    Args:
        user_id: Unique user identifier

    Returns:
        dict: User profile data or None if not found
    """
    try:
        db = get_firestore_client()
        user_ref = db.collection('users').document(user_id)
        user_doc = user_ref.get()

        if not user_doc.exists:
            logger.warning(f"User profile not found: {user_id}")
            return None

        user_data = user_doc.to_dict()
        user_data['user_id'] = user_id

        return user_data

    except Exception as e:
        logger.error(f"Error getting user profile: {str(e)}")
        return None


def update_user_profile(user_id: str, profile_data: Dict[str, Any]) -> bool:
    """
    Update user profile information.

    Args:
        user_id: Unique user identifier
        profile_data: Profile data to update

    Returns:
        bool: True if successful, False otherwise
    """
    try:
        db = get_firestore_client()
        user_ref = db.collection('users').document(user_id)

        # Check if user exists
        user_doc = user_ref.get()
        if not user_doc.exists:
            logger.error(f"Cannot update profile - user not found: {user_id}")
            return False

        # Prepare update data
        update_data = {
            'preferred_language': profile_data.get('preferred_language', 'English'),
            'crops_cultivated': profile_data.get('crops_cultivated', []),
            'location': profile_data.get('location'),
            'latitude': profile_data.get('latitude'),
            'longitude': profile_data.get('longitude'),
            'land_size': profile_data.get('land_size'),
            'land_size_unit': profile_data.get('land_size_unit', 'acres'),
            'farming_experience': profile_data.get('farming_experience'),
            'farming_type': profile_data.get('farming_type'),
            'additional_info': profile_data.get('additional_info'),
            'is_profile_complete': True,
            'updated_at': datetime.now(timezone.utc)
        }

        # Remove None values
        update_data = {k: v for k, v in update_data.items() if v is not None}

        user_ref.update(update_data)
        logger.info(f"Updated user profile: {user_id}")
        return True

    except Exception as e:
        logger.error(f"Error updating user profile: {str(e)}")
        return False


def get_user_context_for_chat(user_id: str) -> str:
    """
    Get user context string for AI chat personalization.

    Args:
        user_id: Unique user identifier

    Returns:
        str: Context string for AI
    """
    try:
        user_profile = get_user_profile(user_id)
        if not user_profile:
            return "User context not available. Provide general farming advice."

        from auth import get_user_context_for_ai
        return get_user_context_for_ai(user_profile)

    except Exception as e:
        logger.error(f"Error getting user context: {str(e)}")
        return "User context not available. Provide general farming advice."


def delete_user_account(user_id: str) -> bool:
    """
    Delete user account and all associated data.

    Args:
        user_id: Unique user identifier

    Returns:
        bool: True if successful, False otherwise
    """
    try:
        db = get_firestore_client()

        # Delete user sessions
        sessions_ref = db.collection('users').document(user_id).collection('sessions')
        sessions = sessions_ref.stream()

        batch = db.batch()
        delete_count = 0

        for session in sessions:
            # Delete messages in each session
            messages_ref = session.reference.collection('messages')
            messages = messages_ref.stream()

            for message in messages:
                batch.delete(message.reference)
                delete_count += 1

                if delete_count % 500 == 0:
                    batch.commit()
                    batch = db.batch()

            # Delete session
            batch.delete(session.reference)
            delete_count += 1

            if delete_count % 500 == 0:
                batch.commit()
                batch = db.batch()

        # Delete user files
        files_ref = db.collection('users').document(user_id).collection('files')
        files = files_ref.stream()

        for file_doc in files:
            batch.delete(file_doc.reference)
            delete_count += 1

            if delete_count % 500 == 0:
                batch.commit()
                batch = db.batch()

        # Commit remaining deletes
        if delete_count % 500 != 0:
            batch.commit()

        # Finally delete user document
        user_ref = db.collection('users').document(user_id)
        user_ref.delete()

        logger.info(f"Deleted user account and all data: {user_id}")
        return True

    except Exception as e:
        logger.error(f"Error deleting user account: {str(e)}")
        return False