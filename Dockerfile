FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN apt-get update
RUN apt-get install zbar-tools -y
CMD ["python", "bot.py"]
