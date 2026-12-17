# 1. Use Python 3.12 as the base image
FROM python:3.12-slim

# 2. Set the working directory inside the container
WORKDIR /app

# 3. Copy the dependencies file
COPY requirements.txt .

# 4. Install the required Python packages
RUN pip install --no-cache-dir -r requirements.txt

# 5. Copy the Streamlit application with the selected model (app/model.joblib, app/model_meta.json)
COPY app/ ./app/

# 6. Document the port used by Streamlit
EXPOSE 8501

# 7. Start the Streamlit application
CMD ["streamlit", "run", "app/app.py", "--server.port=8501", "--server.address=0.0.0.0"]