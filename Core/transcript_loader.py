import re
import youtube_transcript_api 
from langchain_core.documents import Document

def get_video_id(url):
    pattern = r"(?:v=|\/)([0-9A-Za-z_-]{11}).*"
    match = re.search(pattern, url)
    return match.group(1) if match else None

def load_youtube_transcript(url):
    video_id = get_video_id(url)
    if not video_id:
        raise ValueError("Invalid YouTube URL")

    try:
        # Initialize the API object 
        api_instance = youtube_transcript_api.YouTubeTranscriptApi()
        
        # Use .fetch() with fallback languages
        raw_transcript = api_instance.fetch(video_id, languages=['en', 'hi'])
        
        documents = []
        for entry in raw_transcript:
            # Access attributes using dot notation (The Fix)
            doc = Document(
                page_content=entry.text,
                metadata={
                    "source": url,
                    "start_seconds": entry.start
                }
            )
            documents.append(doc)
            
        return documents
    except Exception as e:
        print(f"Detailed Error: {type(e).__name__} - {e}")
        if "attribute 'get_transcript'" in str(e):
            raise Exception("Library Update: Use api_instance.fetch() instead of get_transcript()")
        raise Exception(f"Transcript Fetch Failed: {str(e)}")