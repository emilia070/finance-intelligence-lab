# Publishing the project as a public GitHub repository

Time needed: about 15 minutes. Do this **after** you have copied the folder to your Mac
(see `setup_guide.md`). Running the pipeline first is recommended so the charts appear in the README.

## Step 1. Create a GitHub account and an empty repository
1. Sign up at https://github.com if you don't have an account.
2. Click **+** (top right) > **New repository**.
3. Repository name: `finance-intelligence-lab`
4. Description: *Institutional investment, quant research and financial risk analytics in Python, SQL and Power BI*
5. Select **Public**.
6. Leave *Add a README*, *.gitignore* and *license* **unticked** (the project already has them;
   ticking them causes a conflict on the first push).
7. Click **Create repository**. Keep the page open: it shows your repository URL,
   e.g. `https://github.com/<your-username>/finance-intelligence-lab.git`.

## Step 2. Tell git who you are (once per computer)
```bash
git config --global user.name "Your Name"
git config --global user.email "the-email-you-used-on-github@example.com"
git config --global init.defaultBranch main
```
Tip: GitHub can hide your real email. Settings > Emails > tick *Keep my email address private*,
then use the `...@users.noreply.github.com` address it shows you.

## Step 3. Turn the folder into a git repository
```bash
cd ~/Projects/finance-intelligence-lab
git init
```

## Step 4. Check that no secrets or data will be uploaded
The `.gitignore` file already excludes `.env`, `data/raw/`, `data/processed/`, `data/exports/`,
the SQLite database, `.venv/` and caches. Verify:
```bash
git status                     # lists what WILL be added
git check-ignore -v .env       # must print a line mentioning .gitignore
git check-ignore -v data/raw/prices
```
If `.env` or any data file appears under "Untracked files" in `git status`, stop and fix
`.gitignore` before continuing.

Why data is excluded: it can be large, it is rebuilt by one command, and providers such as
Yahoo Finance do not allow redistribution of their data. Generated reports, charts and Excel
models *are* included so visitors can see results without running anything.

## Step 5. First commit
```bash
git add .
git status                     # double-check one last time
git commit -m "Initial commit: Finance Intelligence Lab modules 01-05"
```

## Step 6. Connect to GitHub and push
```bash
git remote add origin https://github.com/<your-username>/finance-intelligence-lab.git
git branch -M main
git push -u origin main
```
GitHub no longer accepts your account password in the terminal. Use one of these:
* **Easiest: GitHub CLI.** `brew install gh`, then `gh auth login` (choose GitHub.com > HTTPS >
  Login with a web browser). After that `git push` just works.
* **Personal access token.** GitHub > Settings > Developer settings > Personal access tokens >
  Fine-grained tokens > Generate. Give it access to this repository with *Contents: Read and write*.
  When `git push` asks for a password, paste the token. Never put the token in any file in the repo.
* **No terminal:** GitHub Desktop (desktop.github.com) > File > Add local repository > Publish repository
  (untick *Keep this code private*).

Refresh the GitHub page: your code is live and public.

## Step 7. Make it look professional
* On the repo page, click the gear next to **About**: add the description, and topics such as
  `quantitative-finance`, `portfolio-optimization`, `backtesting`, `risk-management`, `var`,
  `credit-risk`, `python`, `postgresql`, `power-bi`.
* Pin the repository on your profile (Profile > Customize your pins).
* Add Power BI screenshots to `docs/powerbi/screenshots/` and link them in the README.

## Everyday workflow after the first push
```bash
git status                       # what changed?
git add <files>                  # or: git add .
git commit -m "Describe the change, e.g. Add regime analysis to Module 03"
git push
```
Commit often with clear messages; recruiters do look at commit history.

## If something goes wrong
| Message | Meaning and fix |
|---|---|
| `remote origin already exists` | `git remote set-url origin <url>` |
| `rejected ... fetch first` | You created the repo with a README. Run `git pull origin main --rebase --allow-unrelated-histories`, then `git push` |
| `Authentication failed` | Use `gh auth login` or a token (step 6) |
| You committed `.env` by accident | Remove it: `git rm --cached .env`, commit, push, **and change the secret** (anything pushed publicly should be treated as leaked) |
| `file exceeds GitHub's file size limit of 100 MB` | Add that file to `.gitignore`, `git rm --cached <file>`, commit again |
