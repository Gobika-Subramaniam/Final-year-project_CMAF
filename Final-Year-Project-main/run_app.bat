@echo off
echo Starting Backend...
start "Python Backend" cmd /k "uvicorn api:app --host 0.0.0.0 --port 8000 --reload"

echo Starting Frontend...
cd Frontend
start "Expo Frontend" cmd /k "npx expo start"
