Purpose: Extracts and analyzes the most "viral" moments from YouTube videos

Key Features:

Virality Scoring: Calculates Virality_Score = Views / Channel_Subscribers
Heatmap Detection: Uses YouTube's heatmap data to find peak engagement moments
Rich Metadata Extraction: Gathers:
Views, Subscribers, Likes
Upload date and tags
Viral time range (15-second window around peak)
Dual Transcript Capture:
Tries to extract captions first
Falls back to AI transcription if captions unavailable
Thumbnail Extraction: Downloads video thumbnails
Comprehensive Output: Creates a CSV with all metadata for training datasets
Workflow:

Reads YouTube URLs from CSV
Fetches video metadata and heatmap data
Calculates virality metrics
Extracts the most viral 15-second segment's transcript
Downloads thumbnail
Outputs structured CSV with complete metadata
