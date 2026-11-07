
import unittest
from selenium import webdriver
from selenium.webdriver.chrome.options import Options


class TestFastAPIWithSelenium(unittest.TestCase):

    def test_swagger_documentation(self):
        options = Options()

        options.binary_location = (
            "/mnt/c/Program Files/Google/Chrome/Application/chrome.exe"
        )

        options.add_argument("--start-maximized")
        options.add_argument("--no-first-run")

        driver = webdriver.Chrome(options=options)

        try:
            driver.get("http://localhost:8002/docs")

            print("URL actuelle :", driver.current_url)
            print("Titre :", driver.title)

            self.assertIn("/docs", driver.current_url)
            self.assertIn("API de prédiction du churn", driver.title)

        finally:
            driver.quit()


if __name__ == "__main__":
    unittest.main()













 
















