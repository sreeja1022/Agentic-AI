import sqlite3

con = sqlite3.connect("memory.db")
cur = con.cursor()

cur.execute("SELECT name FROM sqlite_master WHERE type='table';")
tables = cur.fetchall()

print("Tables in memory.db:")
for t in tables:
    print("-", t[0])

con.close()
