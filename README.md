# Coffee Machine Diagnostic Agent — lokalne MVP dla Saeco GranAroma

Polskojęzyczny asystent do wstępnej diagnostyki automatycznych ekspresów do kawy. Działa lokalnie w terminalu. Użytkownik opisuje objaw własnymi słowami, a agent dobiera pytania, zapamiętuje odpowiedzi i podpowiada, co można bezpiecznie sprawdzić. Rozmową steruje **LangGraph**, a lokalny model **Bielik 4.5B Instruct** działa przez **Ollamę**.

Projekt łączy moje doświadczenie w serwisowaniu ekspresów z zainteresowaniem programowaniem i modelami językowymi. Rozwijam go na podstawie sytuacji, które znam z pracy. Na przykład przy zgłoszeniu „woda pod ekspresem” ważne jest dla mnie rozróżnienie, gdzie użytkownik widzi wodę i co pozwoliłoby ustalić źródło wycieku.

**Aktualny etap:** działające MVP, które uruchomiłem i przetestowałem lokalnie na komputerze. Główną serią objętą próbami jest **Saeco GranAroma**. Agent rozpoznaje opisane poniżej grupy objawów i wskazuje prawdopodobne przyczyny na podstawie przypadków z mojej praktyki serwisowej. Dotychczasowe próby obejmują wybrane rozmowy diagnostyczne. Trafność dla wszystkich awarii tej serii pozostaje do zmierzenia.

| Zgłoszenie użytkownika | Co pomaga zawęzić przyczynę |
|---|---|
| Ekspres mieli, ale kawa jest bardzo słaba | Śladowa ilość fusów po napoju i praca młynka kierują uwagę na wsypkę. Kawa widoczna w zatkanym kanale prowadzi do innego tropu. |
| Ekspres prosi o napełnienie układu | Agent pyta o pompę i rzeczywisty wypływ. Prawidłowy strumień mimo komunikatu wskazuje na możliwy problem z pomiarem przepływu. |
| Przy płukaniu woda leci kroplami | Porównanie z poborem gorącej wody pomaga rozważyć niedrożność obiegu lub zatkane sito zaparzacza. |
| Z tyłu ekspresu widać wodę | Agent korzysta z przypadku serwisowego GranAromy i wskazuje układ zrzutowy jako możliwe źródło wycieku. |

## Przykładowa rozmowa — wyciek w Saeco GranAroma

Przy nowym przypadku podaj markę i nazwę modelu lub serii w osobnych polach. W tej rozmowie wystarczą `Saeco` i `Gran Aroma`.

> **Użytkownik:** Woda się leje z ekspresu.
>
> **Agent:** Gdzie pojawia się woda?
>
> **Użytkownik:** Woda z tyłu ekspresu.
>
> **Agent:** W Saeco GranAroma wyciek z tyłu najprawdopodobniej pochodzi z zaworu spustowego. Źródło wymaga potwierdzenia w serwisie.

## Jak powstaje odpowiedź

1. **Stan rozmowy.** Graf zapisuje rozpoznane fakty, m.in. miejsce pojawienia się wody, moment usterki i dźwięk młynka. Pamięć jednego przypadku działa w obrębie uruchomionego programu.
   W rozmowach o przepływie wody i młynku Bielik odczytuje obserwacje z wypowiedzi użytkownika. Program sprawdza cytaty, zachowuje fakty między turami i porównuje ich kombinacje z warunkami zapisanymi w bazie.
2. **Wyszukiwanie w JSON.** Agent porównuje słowa z opisu z objawami i frazami w bazie oraz uwzględnia ograniczenia marki, modelu i serii. Wynik dopasowania opisuje podobieństwo tekstu. Na jego podstawie nie da się wyliczyć prawdopodobieństwa awarii.
3. **Wybór kolejnego kroku.** Przy słabym dopasowaniu graf prosi o szczegóły. Kiedy potrzebny jest wybór rekordu i tylko jeden spełnia próg, graf korzysta z niego bezpośrednio. Przy kilku kandydatach przekazuje ich opisy Bielikowi, który może wskazać rekord lub zrezygnować z wyboru.
4. **Hipoteza i sprawdzenie.** Program pobiera możliwe przyczyny i zalecane czynności z wybranego rekordu. Pilnuje, o co jeszcze warto zapytać i które porady użytkownik już otrzymał.

## Uruchomienie przez Docker Compose

Uruchom Docker Desktop w trybie kontenerów Linux. W katalogu projektu przygotuj obraz aplikacji i pobierz Bielika do magazynu Ollamy w kontenerze (około 5,1 GB):

```powershell
docker compose build app
docker compose up -d --wait ollama
docker compose exec ollama ollama pull SpeakLeash/bielik-4.5b-v3.0-instruct:Q8_0
```

Rozpocznij rozmowę w terminalu:

```powershell
docker compose run --rm app
```

Przy kolejnym uruchomieniu wystarczy ostatnie polecenie. Model działa na CPU. Wolumen `models` przechowuje pobranego Bielika, a `submissions` przechowuje lokalną bazę zgłoszeń. Polecenie `docker compose down` zatrzymuje zestaw i zachowuje oba wolumeny. Opcja `-v` usuwa ich zawartość. Zgłoszenia zapisane w wersji dockerowej można wyświetlić poleceniem `docker compose run --rm app python admin.py list`.

## Uruchomienie na Windows bez Dockera

Potrzebujesz Pythona 3.13, PowerShella i zainstalowanej Ollamy. W katalogu projektu wykonaj:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
ollama pull SpeakLeash/bielik-4.5b-v3.0-instruct:Q8_0
python app.py
```

Uruchom Ollamę przed rozmową. Głównym punktem wejścia jest `python app.py`. Do podglądu dopasowanych rekordów i zapamiętanych obserwacji po każdej odpowiedzi służy `python demo_chat.py`.

## Zgłoszenia i prywatność

Po zakończeniu rozmowy można dobrowolnie zapisać przypadek do ręcznej weryfikacji. Aplikacja zwraca numer zgłoszenia. W tej samej instalacji wpisz `status` przy pytaniu `Objawy:`, a następnie podaj numer. Lokalna baza SQLite przechowuje zgłoszenia oddzielnie od bazy wiedzy JSON. Podanie e-maila jest opcjonalne i wymaga zgody na zapis; wysyłka wiadomości jest obecnie nieaktywna.

```powershell
python admin.py list --status pending
```

## Kod i testy

- [src/agent.py](src/agent.py) — stan rozmowy, graf LangGraph i integracja z Bielikiem.
- [src/component_dialogue.py](src/component_dialogue.py) — odczyt obserwacji, dobór pytań i reguły diagnostyczne dla młynka i obiegu wody.
- [src/knowledge_base.py](src/knowledge_base.py) — wyszukiwanie usterek w [bazie przypadków](data/faults.json). [Katalog urządzeń](data/machines.json) zawiera informacje o markach i modelach.
- [src/review_store.py](src/review_store.py) — zapis zgłoszeń, statusów i zdarzeń w SQLite.
- [tests/](tests/) — testy wyszukiwania, rozmów wieloturowych, CLI i obsługi zgłoszeń. Można je uruchomić bez aktywnej Ollamy.

```powershell
python -m unittest discover -s tests -v
```

## Dalsze prace

Przy kolejnych testach chcę porównać hipotezy agenta z przyczynami potwierdzonymi po naprawie. Do sprawdzenia zostały również poniższe przypadki.

| Objaw do zbadania | Hipoteza do sprawdzenia |
|---|---|
| Kawa kapie, płynie nierówno lub tylko z jednego z dwóch otworów. | Zabrudzona wylewka kawy. |
| W ekspresie z kapucynatorem mleko płynie niestabilnie lub tylko z jednego z kilku otworów. | Zabrudzony kapucynator w modelach wyposażonych w taki układ. |

Przy opisie „leci z jednej dziurki” pierwsze pytanie powinno ustalić, czy chodzi o kawę, czy o mleko.
