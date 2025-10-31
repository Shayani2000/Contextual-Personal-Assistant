"""
Script to fix envelope card counts
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.storage.database import DatabaseManager

def main():
    """Main function to fix card counts"""
    db_manager = DatabaseManager()
    db_manager.fix_card_counts()
    print("✅ Fixed envelope card counts")

if __name__ == "__main__":
    main()