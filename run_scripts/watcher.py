import os
import time
import shutil

def delete_old_files_and_dirs(directories, exceptions=None):
    """
    Delete files and directories not modified in the last 2 hours, excluding exceptions.
    
    Args:
        directories (list): A list of directories to monitor.
        exceptions (list): A list of file and directory names to exclude from deletion.
    """
    if exceptions is None:
        exceptions = []
    
    # Get current time
    current_time = time.time()

    # Define the age limit in seconds (5 hours)
    age_limit = 5 * 60 * 60  # 5 hours in seconds

    # Function to delete a file or directory if not modified recently
    def delete_if_old(path):
        if os.path.exists(path):
            last_modified = os.path.getmtime(path)
            age = current_time - last_modified
            
            # Check if the file or directory is older than the age limit and is not in exceptions
            if age > age_limit and path not in exceptions:
                if os.path.isdir(path):
                    # Deleting a directory
                    shutil.rmtree(path)
                    print(f"Deleted directory: {path.split("System")[-1]}")
                else:
                    # Deleting a file
                    os.remove(path)
                    print(f"Deleted file: {path.split("System")[-1]}")

    # Normalize directory paths to absolute paths
    directories = [os.path.abspath(d) for d in directories]

    # Iterate over the directories and check only first-level files and directories
    for directory in directories:
        # List files and directories at the first level inside the directory
        with os.scandir(directory) as entries:
            for entry in entries:
                # Exclude directories inside exceptions and check modification time
                entry_path = entry.path
                delete_if_old(entry_path)

def run_watcher():
    """
    Run the watcher every 2 hours to check for old files and directories.
    """
    # Input directories to monitor
    directories = [
        "../System",
        "../System/ckv3/ck_web/_web/DownloadedFiles",
        "../System/ckv3/ck_web/_web/screenshots",
    ]
    
    # List of exceptions (files and dirs to exclude from deletion)
    exceptions = [
        "../System/ckv3",
        "../System/exp.ipynb",
        "../System/scorer.py",
    ]
    exceptions = [os.path.abspath(x) for x in exceptions]  # Convert exception path to absolute path

    # Run the function every 2 hours
    while True:
        delete_old_files_and_dirs(directories, exceptions)
        print("Checked for cache files and directories. Waiting for 5 hours...")
        time.sleep(5 * 60 * 60)  # Sleep for 5 hours

if __name__ == "__main__":
    run_watcher()
