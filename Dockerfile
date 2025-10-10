FROM python:3.10-slim

WORKDIR /app
COPY . /app

# system deps for opencv etc.
RUN apt-get update && apt-get install -y build-essential libgl1-mesa-glx libglib2.0-0 && rm -rf /var/lib/apt/lists/*

RUN pip install --upgrade pip
RUN pip install -r requirements.txt

EXPOSE 8501
CMD ["python", "app.py"]
