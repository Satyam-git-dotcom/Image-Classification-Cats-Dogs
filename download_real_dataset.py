import os
import time
import shutil
import urllib.request
from PIL import Image

def download_real_images(category, count, target_dir):
    os.makedirs(target_dir, exist_ok=True)
    # Clear old files if any
    for f in os.listdir(target_dir):
        os.remove(os.path.join(target_dir, f))
        
    print(f"Downloading {count} real {category} photos...")
    success_count = 0
    attempts = 0
    
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
    
    while success_count < count and attempts < count * 3:
        attempts += 1
        url = f"https://loremflickr.com/300/300/{category}?random={attempts}"
        filepath = os.path.join(target_dir, f"{category}_{success_count+1}.jpg")
        
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=10) as response:
                data = response.read()
                
            with open(filepath, 'wb') as f:
                f.write(data)
                
            # Verify valid image
            with Image.open(filepath) as img:
                img.verify()
                
            # Reopen to check dimensions and RGB mode
            with Image.open(filepath) as img:
                img_rgb = img.convert('RGB').resize((128, 128))
                img_rgb.save(filepath)
                
            success_count += 1
            if success_count % 10 == 0 or success_count == count:
                print(f"  [{category.upper()}] Downloaded {success_count}/{count} images...")
            time.sleep(0.1)
        except Exception as e:
            if os.path.exists(filepath):
                os.remove(filepath)
            time.sleep(0.2)
            
    print(f"Finished downloading {success_count} real {category} images.")
    return success_count

if __name__ == '__main__':
    cats_downloaded = download_real_images('cat', 100, 'dataset/cats')
    dogs_downloaded = download_real_images('dog', 100, 'dataset/dogs')
    print(f"\nReal Dataset Ready: {cats_downloaded} Cats, {dogs_downloaded} Dogs.")
