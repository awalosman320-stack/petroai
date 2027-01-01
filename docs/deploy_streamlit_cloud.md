# Put PETROAI online (Streamlit Community Cloud)

Community Cloud is free. It builds the app from your GitHub repository and gives it an
address like `https://petroai.streamlit.app`.

## Before you start

- The repository must contain `requirements.txt` (installs PETROAI from `pyproject.toml`)
  and `.streamlit/config.toml`. Both are in v1.0.1.
- Anyone who can open the app can use your Claude API credit. Always set
  `PETROAI_APP_PASSWORD`, and set a monthly spend limit in the Anthropic Console.
- Everyone who unlocks the app shares the same storage, and Community Cloud deletes it when
  the app restarts or sleeps. Keep your own copies of anything you upload.

## Deploy

1. Go to https://share.streamlit.io and sign in with GitHub. Allow access to your
   repositories when asked.
2. Click **Create app**, then **Deploy a public app from GitHub** (or the option to pick a
   repository).
3. Fill in:
   - Repository: `awalosman320-stack/petroai`
   - Branch: `main`
   - Main file path: `app/Home.py`
   - App URL: for example `petroai`
4. Open **Advanced settings**:
   - Python version: **3.12**
   - Secrets: paste (with your own values, keeping the quotes)

     ```toml
     ANTHROPIC_API_KEY = "sk-ant-..."
     PETROAI_APP_PASSWORD = "your long password"
     ```
5. Click **Save**, then **Deploy**. The first build takes a few minutes.

## After it is live

- Pushing to `main` on GitHub updates the app automatically.
- Change the key or password: app menu **⋮ → Settings → Secrets**, then save.
- Share: give people the address and the password. For tighter control, **Share → Only
  specific people can view this app** (one private app is allowed per workspace).
- The app sleeps after a period without visitors; the first visit wakes it up.
- Charts inside PDF/Word reports need Chrome for `kaleido`, which Community Cloud does not
  have. Reports are still produced and say that charts could not be rendered; the charts on
  the pages work normally.

## If the build fails

Open **Manage app** (bottom right of the app) to see the log. The most common causes are a
wrong main file path (must be `app/Home.py`) or a Python version below 3.11.
