import time
import openai
import base64
import json
from localconfig import config
from mistralai import Mistral


gpt_key = config.get("gpt")
mistral_key = config.get("mistral")
PATH = r'Urlaubsantrag-Vorlage.png'





client = openai.OpenAI(api_key=gpt_key)

with open(PATH, "rb") as file:
    encoded_image = base64.b64encode(file.read()).decode("utf-8")

def run_gpt():

    start_time = time.time()
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": "Extrahiere die relevanten Informationen und gebe sie mir ohne zusätzlichen Text im JSON Format zurück. Verwende für die Beschriftung der Keys nur Kleinbuchstaben und Unterstriche, sowie keine Umlaute. Bei angekreuzten Kontrollkästchen füge diese bitte entsprechend mit zur Auswertung hinzu. Es sollten keine Elemente des Dokuments ausgelassen werden, egal ob diese ausgefüllt sind, oder nicht."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Hier ist das Bild mit den Daten:"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded_image}"}}
                ]
            }
        ],
        max_tokens=1000,
        temperature=0.0,
        response_format={"type": "json_object"}
    )
    end_time = time.time()
    duration = end_time - start_time
    print(f"Dauer Anfrage gpt: {duration}")

    extracted_data = response.choices[0].message.content
    result = json.loads(extracted_data)
    return result, duration

def run_pixtral(gpt_json):

    pixtral_prompt = f"""
        Du validierst extrahierte Felder aus einem Dokument. 
        Vergleiche die JSON-Daten mit dem sichtbaren Inhalt des Bildes.

        Gib das Ergebnis ausschließlich als JSON im folgenden Format zurück:

        {{
        "status": "valid" oder "invalid",
        "abweichungen": [
            {{
                "feld": "<feldname>",
                "extrahiert": "<wert>",
                "korrekt_im_dokument": "<wert>",
                "bewertung": "<beschreibung>"
            }}
        ],
        "begruendung": "<kurze zusammenfassung>"
        }}

        Regeln:
        - Wenn keine Abweichungen vorhanden sind → `"status": "valid"` und `"abweichungen": []`
        - Wenn Abweichungen vorhanden sind → `"status": "invalid"` und liste alle einzeln auf.
        - Schreibe KEINEN erklärenden Fließtext außerhalb des JSON.
        - KEINE Markdown-Formatierung, keine Sternchen.

        Extrahierte JSON-Daten zur Prüfung:
        {json.dumps(gpt_json, indent=2)}
        """



    start_time = time.time()
    client = Mistral(api_key=mistral_key)
    response = client.chat.complete(
        model="pixtral-large-latest",
        messages=[
            {"role": "system", "content": "Du validierst Extraktionsdaten aus Dokumenten. Sei präzise und begründet."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": pixtral_prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded_image}"}}
                ]
            }
        ],
        temperature=0.0
    )
    end_time = time.time()
    duration = end_time - start_time
    print(f"Dauer Anfrage pixtral: {duration}")


    validation_result = response.choices[0].message.content
    return validation_result, duration


if __name__ == "__main__":
    gpt_output, gpt_duration = run_gpt()
    print("Erste Extraktion:", gpt_output)

    pixtral_output, pixtral_duration = run_pixtral(gpt_output)
    print("Validierung durch Pixtral:", pixtral_output)

    result_data = {
        "gpt_output": gpt_output,
        "gpt_duration_seconds": round(gpt_duration, 3),
        "pixtral_output": pixtral_output.strip(),
        "pixtral_duration_seconds": round(pixtral_duration, 3),
    }

    with open("ergebnisse.json", "w", encoding="utf-8") as f:
        json.dump(result_data, f, ensure_ascii=False, indent=4)



