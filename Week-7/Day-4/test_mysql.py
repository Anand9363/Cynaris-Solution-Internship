
import mysql.connector
from dotenv import load_dotenv
import os

load_dotenv()

try:
    connection = mysql.connector.connect(
        host=os.getenv("MYSQL_HOST"),
        user=os.getenv("MYSQL_USER"),
        password=os.getenv("MYSQL_PASSWORD")
    )

    print("MySQL Connection Successful!")

    connection.close()

except mysql.connector.Error as e:
    print("MySQL Connection Failed!")
    print(e)
