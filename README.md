# CPSC-222-Quantified-Self-JG
Quantified Self Project for Intro to Data Science

## Project Description:
This project looks into around a years worth of my spotify listening data and explores the nature of how I skip. I train both kNN and a Decision Tree to look into whether  or not I will skip a song. A skip is being defined as <30 seconds worth of listening. The main writeup exists within `Quantified Self.ipynb`.

## Requirements to run
Theres no API work being done here so all thats necessary are the files within the Github Repo and the appropriate libraries:
* pandas
* numpy
* matplotlib
* scipy
* scikit-learn

## Project Organization
* Quantified Self.ipynb: the complete project report
* utils.py: reusable functions for data analysis
* Data: StreamingHistory_music_(0-2).json and Playlist1.json all plays and playlists gained from spotify
* Additional Files: days_week.csv and academic_calendar.csv, reference files to help with table joins
* Output: daily_summary.csv and classification_results.csv, Summary stats and classifier outcomes
