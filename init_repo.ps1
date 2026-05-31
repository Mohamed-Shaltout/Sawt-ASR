Write-Host "Initializing new Sawt-ASR Git Repository..." -ForegroundColor Cyan

# Check if git is available
if (-not (Get-Command "git" -ErrorAction SilentlyContinue)) {
    Write-Host "Error: Git is not installed or not in your PATH." -ForegroundColor Red
    exit
}

# Initialize the repository
git init

# Add all files (respecting the .gitignore we created earlier)
git add .

# Create the initial commit
git commit -m "Initial commit of Sawt-ASR"

Write-Host "Repository successfully initialized and committed!" -ForegroundColor Green
Write-Host "To push to GitHub, run the following commands:" -ForegroundColor Yellow
Write-Host '  git branch -M main'
Write-Host '  git remote add origin https://github.com/YOUR_USERNAME/Sawt-ASR.git'
Write-Host '  git push -u origin main'
