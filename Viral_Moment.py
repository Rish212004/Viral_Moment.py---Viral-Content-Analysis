import sys
# --- 🛑 NUCLEAR FIX ---
sys.modules['tensorflow'] = None 

import os
import csv
import re
import glob
import shutil
import warnings
import datetime
import tkinter as tk
from tkinter import filedialog
import yt_dlp
import torch
from transformers import pipeline

# --- CONFIGURATION ---
VIRAL_DURATION = 15 
WHISPER_MODEL = "distil-whisper/distil-small.en"

warnings.filterwarnings("ignore")

def select_csv_file():
    root = tk.Tk()
    root.withdraw()
    print("📂 Waiting for file selection...")
    file_path = filedialog.askopenfilename(
        title="Select your CSV file",
        filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
    )
    return file_path

def load_whisper_model():
    if torch.backends.mps.is_available():
        device = "mps"
        print("   ✅ Fallback AI: Mac GPU (MPS)")
    elif torch.cuda.is_available():
        device = "cuda"
        print("   ✅ Fallback AI: NVIDIA GPU")
    else:
        device = "cpu"
        print("   ⚠️ Fallback AI: CPU")
    return pipeline("automatic-speech-recognition", model=WHISPER_MODEL, device=device)

def sanitize_filename(name):
    return re.sub(r'[\\/*?:"<>|]', "", name).strip()[:100]

def get_viral_timestamps(info_dict):
    heatmap = info_dict.get('heatmap')
    duration = info_dict.get('duration', 0)
    if not heatmap: return 0, VIRAL_DURATION
    try:
        best_segment = max(heatmap, key=lambda x: x.get('value', 0))
        peak_time = best_segment.get('start_time', 0)
        half_window = VIRAL_DURATION / 2
        start = max(0, peak_time - half_window)
        end = min(duration, peak_time + half_window)
        return start, end
    except: return 0, VIRAL_DURATION

def parse_vtt_for_time_range(vtt_content, start_time, end_time):
    lines = vtt_content.splitlines()
    extracted_text = []
    time_pattern = re.compile(r"(\d{2}:\d{2}:\d{2}\.\d{3}) --> (\d{2}:\d{2}:\d{2}\.\d{3})")
    capture = False
    for line in lines:
        if "-->" in line:
            match = time_pattern.search(line)
            if match:
                def str_to_sec(t):
                    p = re.split('[:.]', t)
                    return int(p[0])*3600 + int(p[1])*60 + int(p[2]) + int(p[3])/1000
                s = str_to_sec(match.group(1))
                e = str_to_sec(match.group(2))
                if e >= start_time and s <= end_time: capture = True
                else: capture = False
        elif capture and line.strip() and not line.startswith("WEBVTT"):
            clean = re.sub(r'<[^>]+>', '', line).strip()
            if clean and (not extracted_text or extracted_text[-1] != clean):
                extracted_text.append(clean)
    return " ".join(extracted_text)

def transcribe_specific_clip(ai_pipe, youtube_url, start, end, temp_path):
    # Ensure .mp3 extension
    if not temp_path.endswith(".mp3"): temp_path += ".mp3"
    ydl_opts = {
        'format': 'bestaudio/best',
        'outtmpl': temp_path.replace(".mp3", ""),
        'postprocessors': [{'key': 'FFmpegExtractAudio','preferredcodec': 'mp3','preferredquality': '192'}],
        'quiet': True, 'no_warnings': True,
        'download_ranges': lambda info, ydl: [{'start_time': start, 'end_time': end}],
        'force_keyframes_at_cuts': True,
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl: ydl.download([youtube_url])
        if os.path.exists(temp_path):
            result = ai_pipe(temp_path)
            os.remove(temp_path)
            return result["text"].strip()
        else: return "N/A"
    except: return "N/A"

def process_single_video(youtube_url, folder, ai_pipe):
    print(f"\n🔎 Processing: {youtube_url}")
    
    # 1. Fetch RICH Metadata
    ydl_opts_meta = {'quiet': True, 'skip_download': True, 'ignoreerrors': True}
    try:
        with yt_dlp.YoutubeDL(ydl_opts_meta) as ydl:
            info = ydl.extract_info(youtube_url, download=False)
            if not info: return None
            
            title = info.get('title', 'Unknown')
            views = info.get('view_count', 0)
            
            # --- NEW DATA POINTS ---
            subs = info.get('channel_follower_count', 0) # Subscribers
            likes = info.get('like_count', 0)
            upload_date = info.get('upload_date', 'N/A') # YYYYMMDD
            tags = ",".join(info.get('tags', [])[:5]) # Top 5 tags
            
            # Calculate Virality Score (Views / Subs)
            # Avoid division by zero
            if subs and subs > 0:
                viral_score = round(views / subs, 2)
            else:
                viral_score = 0
            
            start, end = get_viral_timestamps(info)
            time_range_str = f"{datetime.timedelta(seconds=int(start))} - {datetime.timedelta(seconds=int(end))}"
    except: return None

    clean_title = sanitize_filename(title)
    output_base = os.path.join(folder, clean_title)
    
    print(f"   📝 Title: {title[:30]}...")
    print(f"   📈 Score: {viral_score} (Views/Subs)")

    # 2. Try Captions
    viral_script = "N/A"
    got_captions = False
    
    try:
        ydl_opts_subs = {
            'skip_download': True, 'writesubtitles': True, 'writeautomaticsub': True,
            'outtmpl': output_base, 'subtitleslangs': ['en'], 'subtitlesformat': 'vtt',
            'quiet': True, 'no_warnings': True
        }
        with yt_dlp.YoutubeDL(ydl_opts_subs) as ydl:
            ydl.download([youtube_url])
        vtt_files = glob.glob(f"{glob.escape(output_base)}*.vtt")
        if vtt_files:
            with open(vtt_files[0], 'r', encoding='utf-8') as f:
                viral_script = parse_vtt_for_time_range(f.read(), start, end)
            os.remove(vtt_files[0])
            got_captions = True
    except: pass

    # 3. Fallback to AI
    if not got_captions:
        temp_audio = os.path.join(folder, f"temp_{clean_title}")
        viral_script = transcribe_specific_clip(ai_pipe, youtube_url, start, end, temp_audio)

    # 4. Thumbnail
    thumb_filename = f"{clean_title}.jpg"
    try:
        ydl_opts_thumb = {
            'skip_download': True, 'writethumbnail': True,
            'outtmpl': output_base, 'postprocessors': [{'key': 'FFmpegThumbnailsConvertor', 'format': 'jpg'}],
            'quiet': True, 'no_warnings': True
        }
        with yt_dlp.YoutubeDL(ydl_opts_thumb) as ydl: ydl.download([youtube_url])
    except: pass

    # Return EVERYTHING
    return [title, views, subs, likes, viral_score, upload_date, tags, time_range_str, viral_script, thumb_filename, youtube_url]

if __name__ == "__main__":
    input_csv = select_csv_file()
    if not input_csv: exit()

    csv_dir = os.path.dirname(input_csv)
    output_folder = os.path.join(csv_dir, "dataset_rich_metadata")
    output_csv = os.path.join(csv_dir, "rich_training_data.csv")
    
    if os.path.exists(output_folder): shutil.rmtree(output_folder)
    os.makedirs(output_folder)

    ai_pipe = load_whisper_model()

    links = []
    with open(input_csv, 'r') as f:
        for row in csv.reader(f):
            if row:
                for item in row:
                    if "http" in item: links.append(item.strip()); break
    
    with open(output_csv, 'w', newline='', encoding='utf-8') as outfile:
        writer = csv.writer(outfile)
        # --- NEW HEADER ---
        writer.writerow(["Title", "Views", "Channel_Subs", "Likes", "Virality_Score", "Upload_Date", "Tags", "Viral_Range", "Script", "Thumbnail", "Link"])
        
        for i, link in enumerate(links):
            row = process_single_video(link, output_folder, ai_pipe)
            if row: writer.writerow(row)

    print(f"\n✨ Done! Rich Data saved to: {output_csv}")