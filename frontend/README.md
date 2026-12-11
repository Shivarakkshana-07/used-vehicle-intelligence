# AutoLens frontend with sidebar navigation

Static HTML/CSS/JavaScript frontend for the Used Vehicle Intelligence FastAPI backend.

## Features
- Sidebar navigation with separate Dashboard, Price Prediction, Market Insights and Model Performance views.
- Responsive mobile navigation.
- Live API integration with `/health`, `/dashboard`, `/metrics` and `/predict`.

## Run locally
Open `index.html` in a browser or use VS Code Live Server.

## API
Default API base URL: `https://used-vehicle-intelligence.onrender.com`
Change the `API_BASE` constant at the top of `script.js` if required.

## Render Static Site
- Root Directory: `frontend` (when this folder is inside your project repository)
- Build Command: leave blank
- Publish Directory: `.`
