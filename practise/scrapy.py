import requests
url = "https://www.google.com/"
response = requests.get(url)
print(response.status_code)
print(response.text)

from bs4 import BeautifulSoup
html="<html><body><h1>Hello World</h1></body></html>"

soup=BeautifulSoup(html,"html.parser")

print(soup.h1.text)

heading=soup.find("h1")
print(heading.text)

tables=soup.find_all("table")
for table in tables:
    for row in table.find_all("tr"):
          cells=row.find_all(["th", "td"])
          print([cell.text for cell in cells])

links=soup.find_all("a")
for link in links:
     print(link.text.strip())
     print(link.get("href"))

images=soup.find_all("img")
for image in images:
     print(image.get("src"))
     print(image.get("alt"))

data=["Apple","Banana","","Apple"]
cleaned=[x.strip() for x in data if x.strip()]
cleaned=list(set(cleaned))
print(cleaned)

