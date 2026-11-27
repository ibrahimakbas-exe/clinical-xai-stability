param(
    [Parameter(Mandatory=$true)]
    [string]$RepoUrl
)

git init
git add .
git commit -m "Initial commit: 4 clinical datasets, EDA audit script, and progress doc v1.1"
git branch -M main
git remote add origin $RepoUrl
git push -u origin main
