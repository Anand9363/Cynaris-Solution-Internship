
import requests

url = "http://127.0.0.1:5000/cia/sql-analyst"

payload = {
    "question": "Show total number of businesses"
}

response = requests.post(url, json=payload)

print("Status Code:", response.status_code)
print("Response:", response.json())
