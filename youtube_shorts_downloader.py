#!/usr/bin/env python3
"""
YouTube Shorts Downloader for Multiple Categories
Uses yt-dlp to download safe, clean videos from category URL lists
"""

import os
import argparse
import subprocess
from pathlib import Path
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class ShortsDownloader:
    def __init__(self, output_dir="downloads"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

        # Blocked keywords (basic safety filter)
        self.blocked_words = [
    # Adult/sexual
    'nsfw','adult','explicit','sexual','mature','xxx','porn','nude','naked','sexy','hot','spicy',
    'lingerie','fetish','strip','erotic','onlyfans','camgirl','escort','hookup','affair','bdsm',
    
    # Violence/harm
    'murder','kill','stab','shoot','gun','weapon','blood','gore','fight','assault','punch','kick',
    'abuse','slap','choke','suicide','self-harm','bomb','explosion','terror','torture',
    
    # Drugs/alcohol
    'cocaine','heroin','meth','weed','marijuana','pot','420','drugs','drug','ecstasy','lsd',
    'beer','vodka','whiskey','rum','tequila','alcohol','drunk','hangover','bar','club',
    
    # Hate/offensive
    'racist','sexist','homophobic','transphobic','slur','bigot','nazi','kkk','terrorist',
    'idiot','stupid','moron','bitch','bastard','asshole','jerk','dumbass','loser','trash','garbage',
    
    # Gambling/scams
    'casino','bet','gamble','lottery','slots','poker','blackjack','crypto scam','forex scam',
    
    # Sensitive topics for family comedy
    'divorce','infidelity','cheating','affair','politics','election','war','conflict'
]


    def check_yt_dlp(self):
        """Check if yt-dlp is installed"""
        try:
            result = subprocess.run(['yt-dlp', '--version'],
                                    capture_output=True, text=True)
            if result.returncode == 0:
                logger.info(f"yt-dlp version: {result.stdout.strip()}")
                return True
        except FileNotFoundError:
            pass
        logger.error("yt-dlp not found. Install with: pip install yt-dlp")
        return False

    def is_clean(self, title, description):
        """Check if video title/description passes basic safety filter"""
        text = f"{title} {description}".lower()
        return not any(word in text for word in self.blocked_words)

    def download(self, urls, category, max_downloads=10):
        """Download a batch of YouTube Shorts"""
        if not self.check_yt_dlp():
            return

        category_dir = self.output_dir / category
        category_dir.mkdir(parents=True, exist_ok=True)

        downloaded_count = 0
        for url in urls:
            if downloaded_count >= max_downloads:
                break
            logger.info(f"Fetching info: {url}")

            # Get metadata first
            info_cmd = ['yt-dlp', '--dump-json', '--no-download', url]
            result = subprocess.run(info_cmd, capture_output=True, text=True)
            if result.returncode != 0:
                logger.error(f"Failed to fetch info: {url}")
                continue

            import json
            try:
                info = json.loads(result.stdout)
            except Exception as e:
                logger.error(f"Error parsing info for {url}: {e}")
                continue

            title = info.get('title', '')
            description = info.get('description', '')

            if not self.is_clean(title, description):
                logger.info(f"Skipping inappropriate video: {title}")
                continue

            filename = f"{category}_{downloaded_count+1:02d}_%(uploader)s_%(id)s.%(ext)s"
            download_cmd = [
                'yt-dlp',
                '-o', str(category_dir / filename),
                '--format', 'best[height<=720]',
                '--no-playlist',
                url
            ]
            logger.info(f"Downloading: {title}")
            result = subprocess.run(download_cmd)
            if result.returncode == 0:
                downloaded_count += 1
                logger.info(f"Downloaded {downloaded_count}/{max_downloads}")
            else:
                logger.error(f"Failed download: {url}")

        logger.info(f"✅ Finished downloading {downloaded_count} video(s) to {category_dir}")

def read_urls(file_path):
    with open(file_path, 'r') as f:
        return [line.strip() for line in f if line.strip() and not line.startswith('#')]

def cli():
    parser = argparse.ArgumentParser(description="YouTube Shorts Downloader")
    parser.add_argument("--urls-file", required=True, help="Path to text file with YouTube Shorts URLs")
    parser.add_argument("--category", required=True, help="Category name (folder will be created)")
    parser.add_argument("--out", default="downloads", help="Output base directory")
    parser.add_argument("--max", type=int, default=10, help="Max videos to download")
    args = parser.parse_args()

    downloader = ShortsDownloader(output_dir=args.out)
    urls = read_urls(args.urls_file)
    downloader.download(urls, args.category, max_downloads=args.max)

if __name__ == "__main__":
    cli()
