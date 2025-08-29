@echo off
echo Initializing Git repository...
git init
git config --local user.name "Pradeep M"
git config --local user.email "pradeep3103m@gmail.com"
git add .
git commit -m "Initial commit: Customer segmentation project with K-means clustering"
echo.
echo Git repository initialized successfully!
echo.
echo To connect to GitHub, run these commands:
echo git remote add origin https://github.com/pandya3103/SCT_ML_2.git
echo git branch -M main
echo git push -u origin main
echo.
pause