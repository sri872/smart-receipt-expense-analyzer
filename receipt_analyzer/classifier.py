from __future__ import annotations

import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support,
    classification_report as _sklearn_classification_report,
)
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
    GridSearchCV,
)
from sklearn.naive_bayes import ComplementNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

from .database import CATEGORIES


MODEL_PATH = Path(__file__).resolve().parents[1] / "data" / "models" / "expense_classifiers_v2.joblib"
MODEL_VERSION = 3
RANDOM_STATE = 42
_ACTIVE_MODEL_NAME = "MLP"


_REALISTIC_EXAMPLES = {
    "Groceries": [
        "whole foods market organic apples bananas milk bread eggs cheese yogurt total 47.82",
        "safeway chicken breast ground beef broccoli carrots rice pasta sauce total 63.45",
        "trader joes frozen vegetables greek yogurt hummus crackers fruit total 38.91",
        "costco bulk paper towels toilet paper laundry detergent milk eggs total 89.76",
        "aldi fresh produce lettuce tomatoes cucumbers onions potatoes total 24.33",
        "kroger deli meat sliced cheese bread chips soda cookies total 52.18",
        "publix bakery bread donuts muffins croissants coffee creamer total 31.57",
        "walmart grocery great value milk eggs butter bread cereal total 28.94",
        "heb texas beef brisket tortillas salsa avocados limes total 44.62",
        "wegmans seafood salmon shrimp crab legs lemon butter total 67.89",
        "target grocery market pantry staples olive oil vinegar spices total 41.23",
        "meijer fresh fruit strawberries blueberries grapes melon total 35.67",
        "hy vee midwest corn green beans peas cornmeal flour total 19.88",
        "food lion budget chicken thighs rice beans frozen peas total 22.45",
        "giant eagle pennsylvania apples pears peaches plums total 26.78",
        "stop shop northeast bagels cream cheese lox capers total 33.12",
        "ralphs california avocados tomatoes cilantro onions lime total 29.34",
        "vons southern california lettuce tomato bacon ranch dressing total 21.56",
        "shoprite new jersey pasta marinara parmesan garlic bread total 37.89",
        "harris teeter southeast fried chicken biscuits gravy honey total 48.23",
        "winco bulk bins nuts seeds dried fruit granola oats total 31.45",
        "market basket new england lobster rolls clam chowder crackers total 55.67",
        "piggly wiggly south catfish grits collard greens cornbread total 27.89",
        "ingles appalachia country ham biscuits redeye gravy total 24.56",
        "fresh thyme farmers market kale quinoa sweet potatoes total 36.78",
        "sprouts farmers market organic spinach mushrooms tofu total 28.90",
    ],
    "Clothing & Apparel": [
        "macys mens dress shirts ties belts socks underwear total 156.78",
        "nordstrom womens dresses blazers heels handbags jewelry total 289.45",
        "gap kids jeans t-shirts hoodies sneakers backpacks total 124.67",
        "old navy activewear leggings sports bras tanks shorts total 78.34",
        "j crew factory button down shirts chinos sweaters scarves total 198.23",
        "banana republic workwear blouses trousers blazers pumps total 245.89",
        "uniqlo heattech base layers down jackets fleece gloves total 112.45",
        "h&m trendy tops skirts dresses boots accessories total 89.67",
        "zara fast fashion coats leather jackets ankle boots total 167.34",
        "target clothing cat & jack kids pajamas socks underwear total 45.78",
        "walmart george mens work boots jeans flannel shirts total 67.89",
        "kohls sonoma life womens sweaters cardigans scarves total 98.45",
        "tj maxx designer handbags shoes dresses clearance total 134.56",
        "marshalls calvin klein underwear t-shirts boxer briefs total 56.78",
        "ross dress for less womens sandals sundresses hats total 67.23",
        "dsw designer shoe warehouse nike adidas new balance running shoes total 145.67",
        "famous footwear clarks boots loafers dress shoes total 123.45",
        "foot locker jordan basketball shoes socks apparel total 167.89",
        "finish line running gear compression shorts water bottles total 89.34",
        "journeys vans converse doc martens dr martens total 134.56",
        "urban outfitters vintage band tees flannels beanies total 78.90",
        "american eagle outfitters jeans joggers hoodies beanies total 112.34",
        "aerie intimates bralettes underwear loungewear leggings total 65.67",
        "victorias secret pink bras panties sleepwear robes total 89.12",
        "lululemon athletica yoga pants sports bras shorts tanks total 156.78",
        "athleta gap womens running tights jackets headbands total 134.56",
        "under armour heatgear coldgear compression shirts shorts total 98.23",
        "patagonia better sweater fleece jackets vests beanies total 189.45",
        "north face summit series down jackets gloves backpacks total 234.67",
        "columbia sportswear hiking boots rain jackets pants total 167.89",
        "rei co-op hiking socks base layers water bottles total 87.34",
        "eddie bauer flannel shirts jeans vests boots total 145.23",
        "lands end classic chinos sweaters coats mittens total 156.78",
        "ll bean duck boots tote bags flannel lined jeans total 178.90",
        "carhartt workwear duck bib overalls jackets beanies total 134.56",
        "dickies work pants shirts boots belts total 112.34",
        "red wing heritage boots leather care kits socks total 289.45",
        "timberland premium waterproof boots laces insoles total 167.89",
        "dr martens 1460 boots polish laces socks total 145.67",
        "ugg australia sheepskin boots slippers gloves total 189.23",
    ],
    "Food & Dining": [
        "starbucks coffee venti latte croissant breakfast sandwich total 14.87",
        "mcdonalds big mac meal large fries coke chicken nuggets total 12.45",
        "chipotle burrito bowl guacamole chips salsa drink total 18.67",
        "subway footlong turkey sub chips cookie drink total 14.23",
        "panera bread soup salad bread bowl coffee total 16.89",
        "dominos pizza large pepperoni garlic knots soda total 24.56",
        "pizza hut stuffed crust pizza wings breadsticks total 28.34",
        "papa johns pepperoni pizza cheese sticks coke total 26.78",
        "chick fil a chicken sandwich waffle fries lemonade total 13.45",
        "popeyes chicken sandwich cajun fries biscuit drink total 14.67",
        "kfc original recipe bucket mashed potatoes gravy biscuits total 22.34",
        "taco bell crunchwrap supreme doritos locos tacos baja blast total 11.89",
        "wendys dave's single fries frosty chicken nuggets total 12.56",
        "burger king whopper meal onion rings coke total 13.78",
        "five guys bacon cheeseburger fries peanuts coke total 18.90",
        "shake shack shackburger cheese fries shake total 19.45",
        "in n out double double animal style fries shake total 15.67",
        "whataburger honey butter chicken biscuit taquito coffee total 11.23",
        "culvers butterburger cheese curds frozen custard total 16.78",
        "freddys steakburgers shoestring fries frozen custard total 17.89",
        "panda express orange chicken fried rice chow mein egg roll total 14.56",
        "chipotle mexican grill burrito bowl chips guac total 17.34",
        "qdoaba mexican eats queso burrito chips salsa total 15.67",
        "moe's southwest grill homewrecker burrito queso total 16.89",
        "cafe rio sweet pork barbacoa salad chips total 15.23",
        "olive garden unlimited breadsticks salad pasta alfredo total 22.45",
        "red lobster cheddar bay biscuits shrimp linguini total 28.90",
        "texas roadhouse rolls peanuts steak baked potato total 34.56",
        "outback steakhouse bloomin onion steak sweet potato total 31.23",
        "longhorn steakhouse parmesan crusted chicken mac cheese total 26.78",
        "applebees appetizer sampler burger fries total 24.56",
        "chilis baby back ribs fajitas margaritas total 29.89",
        "tgi fridays loaded potato skins jack daniels glaze ribs total 27.34",
        "buffalo wild wings traditional boneless wings fries ranch total 25.67",
        "hometown buffet all you can eat fried chicken mash potatoes total 18.90",
        "golden corral steak shrimp salad bar dessert total 21.45",
        "cracker barrel country fried steak dumplings cornbread total 19.67",
        "dennys grand slam pancakes eggs bacon sausage total 13.45",
        "ihop pancakes omelettes crepes coffee total 16.78",
        "waffle house scattered smothered covered hash browns total 11.23",
        "first watch avocado toast acai bowl coffee total 18.34",
        "original pancake house dutch baby pancakes bacon total 17.89",
        "magnolia bakery banana pudding cupcakes coffee total 12.56",
        "levain bakery chocolate chip walnut cookies milk total 9.87",
        "insomnia cookies warm cookies ice cream milk total 10.23",
        "crumbly cookies cookie sandwich ice cream total 11.45",
    ],
    "Electronics": [
        "best buy macbook pro 14 inch m3 chip 512gb total 1999.00",
        "apple store iphone 15 pro max 256gb natural titanium total 1199.00",
        "micro center nvidia rtx 4090 founders edition total 1799.99",
        "newegg amd ryzen 9 7950x cpu motherboard ram kit total 899.97",
        "b&h photo canon eos r5 mirrorless camera rf lens total 4299.00",
        "sony store playstation 5 slim disc edition spider man 2 total 559.99",
        "microsoft store surface laptop studio 2 intel i7 32gb total 2399.99",
        "samsung galaxy s24 ultra 512gb titanium gray total 1299.99",
        "google store pixel 8 pro 256gb obsidian total 999.00",
        "dell xps 15 9530 oled rtx 4070 32gb 1tb total 2199.00",
        "lenovo thinkpad x1 carbon gen 11 intel i7 32gb total 1899.00",
        "hp spectre x360 14 oled intel i7 16gb 1tb total 1499.99",
        "asus rog zephyrus g14 amd ryzen 9 rtx 4080 total 1799.99",
        "msi stealth 16 studio intel i9 rtx 4070 64gb total 2499.99",
        "razer blade 15 mercury rtx 4080 32gb 1tb total 2699.99",
        "lg ultragear 27gp95r-b 27 inch 4k 144hz monitor total 699.99",
        "samsung odyssey g9 49 inch curved gaming monitor total 1299.99",
        "dell ultrasharp u2723qe 27 inch 4k usb-c hub total 549.99",
        "logitech mx master 3s wireless mouse mx keys keyboard total 199.98",
        "keychron k3 version 2 low profile mechanical keyboard total 129.99",
        "steelseries apex pro tkl magnetic switches total 199.99",
        "sony wh-1000xm5 noise cancelling headphones black total 399.99",
        "bose quietcomfort ultra headphones lunar blue total 429.00",
        "apple airpods pro 2nd generation usb-c total 249.00",
        "samsung galaxy buds2 pro graphite total 229.99",
        "jabra elite 10 titanium black total 249.99",
        "anker 737 power bank 24000mah 140w total 149.99",
        "belkin magsafe 3-in-1 wireless charger stand total 149.99",
        "caldigit ts4 thunderbolt 4 dock 18 ports total 359.99",
        "owc thunderbolt hub 7 ports mac compatible total 199.99",
        "samsung t9 2tb portable ssd usb 3.2 gen 2 total 219.99",
        "wd black sn850x 2tb nvme ssd ps5 compatible total 179.99",
        "seagate expansion 8tb desktop hard drive usb total 159.99",
        "synology ds224+ 2-bay nas enclosure total 299.99",
        "eero pro 6e mesh wifi system 3-pack total 499.99",
        "ubiquiti unifi dream machine pro total 379.00",
        "roku ultra 4k hdr streaming player voice remote total 99.99",
        "apple tv 4k 128gb wifi ethernet total 149.00",
        "nvidia shield tv pro 4k hdr ai upscaling total 199.99",
        "meta quest 3 512gb vr headset total 649.99",
        "valve index vr kit full kit base stations controllers total 999.00",
        "steam deck oled 1tb limited edition total 649.00",
        "asus rog ally z1 extreme 512gb handheld total 699.99",
        "lenovo legion go 1tb amd ryzen z1 extreme total 749.99",
    ],
    "Healthcare & Pharmacy": [
        "cvs pharmacy prescription amoxicillin 500mg 30 tablets copay 12.50",
        "walgreens flu shot immunization insurance covered total 0.00",
        "rite aid blood pressure monitor omron 7 series total 69.99",
        "cvs minute clinic strep test antibiotic prescription total 45.00",
        "walgreens photo contact lens solution opti-free total 18.99",
        "express scripts mail order pharmacy humira pen 40mg total 25.00",
        "kaiser permanente lab work blood test panel copay 20.00",
        "dentist office cleaning x-rays fluoride treatment total 180.00",
        "orthodontist invisalign aligners monthly payment total 225.00",
        "optometrist eye exam contact lens fitting glasses frames total 280.00",
        "warby parker prescription eyeglasses blue light lenses total 145.00",
        "zenni optical single vision glasses anti-reflective coating total 38.95",
        "costco optical exam glasses progressive lenses total 210.00",
        "walmart vision center eye exam contacts astigmatism total 95.00",
        "target optical frames lenses transitions total 180.00",
        "cvs health supplements vitamin d3 5000iu 120 count total 14.99",
        "walgreens probiotics 50 billion cfu 30 capsules total 29.99",
        "gnc protein powder whey isolate 5lb chocolate total 69.99",
        "vitamin shoppe multivitamin women 50+ 120 tablets total 24.99",
        "whole foods market supplements magnesium glycinate 120ct total 22.99",
        "sprouts farmers market collagen peptides powder total 29.99",
        "natural grocers vitamin b complex methylated total 18.99",
        "pharmaca integrity supplements omega-3 fish oil total 24.99",
        "apteka pharmacy compounded prescription hormone cream total 65.00",
        "express care urgent care visit covid test flu test total 75.00",
        "concentra occupational health drug screen physical total 120.00",
        "patient first urgent care x-ray sprained ankle total 150.00",
        "medexpress urgent care stitches tetanus shot total 180.00",
        "nextcare urgent care strep throat antibiotics total 85.00",
        "fastmed urgent care allergic reaction epipen prescription total 95.00",
        "care spot urgent care ear infection amoxicillin total 65.00",
        "hca healthcare emergency room visit chest pain total 2500.00",
        "tenet healthcare er visit broken bone surgery total 15000.00",
        "universal health services psychiatric evaluation therapy total 200.00",
        "ascension health primary care annual physical labs total 0.00",
        "providence health specialist referral cardiology total 50.00",
        "dignity health orthopedic surgeon knee replacement total 35000.00",
        "common spirit health oncology chemotherapy infusion total 5000.00",
        "trinity health rehabilitation physical therapy 12 sessions total 600.00",
        "catholic health home health nurse visits wound care total 0.00",
        "baylor scott white transplant evaluation liver total 1000.00",
        "memorial hermann trauma center helicopter transport total 25000.00",
    ],
    "Transportation": [
        "uber ride downtown to airport 18 miles 25 min total 28.50",
        "lyft xl airport to hotel 22 miles 35 min total 42.75",
        "uber black car service business meeting round trip total 85.00",
        "uber eats delivery fee service fee tip total 12.50",
        "lyft shared ride pool matching passengers total 15.25",
        "yellow cab taxi meter fare airport flat rate total 55.00",
        "nyc taxi medallion manhattan to brooklyn bridge toll total 32.50",
        "chicago taxi o'hare to downtown expressway tolls total 48.75",
        "la taxi lax to santa monica traffic surge pricing total 65.00",
        "dc taxi union station to georgetown rush hour total 22.00",
        "mbta subway charlie card monthly pass unlimited total 90.00",
        "nyc metrocard unlimited ride 30 days total 132.00",
        "chicago cta ventra pass 30 day unlimited total 75.00",
        "dc metro smartrip monthly unlimited metrorail total 120.00",
        "sf muni clipper card monthly pass total 98.00",
        "bart bay area rapid transit monthly pass total 140.00",
        "seattle orca card regional monthly pass total 99.00",
        "portland trimet hop fastpass monthly total 100.00",
        "denver rtd monthly pass local regional total 114.00",
        "minneapolis metro transit go-to card monthly total 85.00",
        "amtrak northeast regional nyc to boston business class total 145.00",
        "amtrak acela express washington to nyc first class total 298.00",
        "amtrak california zephyr chicago to san francisco total 450.00",
        "greyhound bus new york to philadelphia total 25.00",
        "megabus double decker atlanta to nashville total 18.00",
        "flixtrain green bus berlin to munich total 35.00",
        "eurail global pass 2 months unlimited europe total 650.00",
        "japan rail pass 7 day ordinary car total 450.00",
        "london underground oyster card weekly zones 1-2 total 45.00",
        "paris metro navigo week pass zones 1-5 total 30.00",
        "tokyo metro pasmo card suica prepaid total 50.00",
        "uber freight shipping pallet los angeles to phoenix total 450.00",
        "convoy trucking full truckload dallas to houston total 800.00",
        "jb hunt intermodal container port of la to chicago total 2500.00",
        "schneider national dedicated fleet lease purchase total 3500.00",
        "swift transportation refrigerated trailer produce total 1800.00",
        "werner enterprises dry van general freight total 2200.00",
        "knight swift logistics brokered load atlanta to miami total 1200.00",
    ],
    "Fuel": [
        "shell v-power premium 93 octane 15.5 gallons total 62.45",
        "bp ultimate diesel 20.3 gallons total 78.95",
        "exxon mobil synergy supreme+ premium 12.8 gallons total 51.87",
        "chevron with techron supreme 18.2 gallons total 73.65",
        "mobil 1 synthetic oil change filter 5 quarts total 89.99",
        "speedway regular 87 octane 16.7 gallons total 54.23",
        "circle k midgrade 89 octane 14.3 gallons total 52.12",
        "7-eleven diesel 22.5 gallons total 86.45",
        "wawa super premium 93 octane 13.9 gallons total 58.76",
        "sheetz e85 flex fuel 17.8 gallons total 48.95",
        "quiktrip regular unleaded 19.2 gallons total 59.87",
        "costco gas station kirkland signature regular 20.5 gallons total 58.95",
        "sam's club member pricing diesel 25.3 gallons total 89.45",
        "bj's wholesale premium 91 octane 18.7 gallons total 67.23",
        "pilot travel center diesel 100 gallons truck stop total 385.00",
        "flying j truck stop def fluid 2.5 gallons total 18.99",
        "love's travel stop showers parking diesel total 125.00",
        "ta petro truck wash scale diesel total 95.00",
        "kwik trip kwik star midwest ethanol free 15.2 gallons total 54.67",
        "casey's general store pizza fuel combo deal total 35.00",
        "kum & go midwest unleaded 87 16.4 gallons total 52.89",
        "maverik adventure's first stop diesel 22.8 gallons total 82.45",
        "holiday stationstores minnesota premium 91 14.7 gallons total 55.34",
        "raceway georgia regular 87 18.9 gallons total 56.78",
        "race trac florida diesel 24.1 gallons total 87.65",
        "thorntons kentucky ethanol e85 16.3 gallons total 44.56",
        "sheetz pennsylvania made to order food fuel total 65.00",
        "getgo giant eagle fuelperks+ discount 15.6 gallons total 48.90",
        "marathon oil ohio regular 87 17.8 gallons total 54.23",
        "speedway ohio speedee rewards points redeem total 52.34",
        "sunoco pennsylvania ultra 94 octane 13.5 gallons total 58.76",
        "citgo venezuela owned regular 87 19.4 gallons total 58.95",
        "valero texas diesel 21.7 gallons total 79.45",
        "phillips 66 kansas regular 87 18.2 gallons total 53.67",
        "conoco colorado midgrade 89 15.9 gallons total 52.89",
        "76 california premium 91 14.3 gallons total 58.76",
        "arco ampm cash debit only regular 87 16.8 gallons total 52.45",
        "amps california ev charging electrify america 50kwh total 20.00",
        "chargepoint california level 2 charging 25kwh total 8.75",
        "evgo fast charging dc fast 40kwh total 16.00",
        "tesla supercharger california v3 250kw 60kwh total 24.00",
        "electrify america ultra fast 350kw 80kwh total 32.00",
        "blink charging level 2 public parking garage total 12.50",
        "volta free charging sponsored by advertisers total 0.00",
        "chargepoint home flex 240v 50 amp installation total 749.00",
    ],
    "Entertainment": [
        "amc theaters imax spider-man no way home popcorn soda total 38.50",
        "regal cinemas dolby cinema avatar way of water total 24.75",
        "cinemark xd top gun maverick large popcorn drink total 32.45",
        "alamo drafthouse sing along sound of music food drinks total 45.67",
        "netflix premium 4k 4 screens monthly subscription total 19.99",
        "disney plus hulu espn bundle monthly total 19.99",
        "hbo max ad free 4k streaming monthly total 15.99",
        "apple tv plus mlb friday night baseball monthly total 9.99",
        "paramount plus showtime bundle monthly total 11.99",
        "peacock premium plus nfl sunday night football total 9.99",
        "spotify premium individual monthly music podcasts total 10.99",
        "apple music family plan 6 accounts monthly total 16.99",
        "amazon music unlimited individual prime discount total 8.99",
        "youtube premium no ads background play music total 13.99",
        "sirius xm satellite radio all access monthly total 18.99",
        "audible premium plus 1 credit monthly audiobooks total 14.95",
        "kindle unlimited ebooks audiobooks magazines total 11.99",
        "nintendo switch oled model animal crossing edition total 349.99",
        "playstation 5 disc edition god of war ragnarok total 559.99",
        "xbox series x diablo iv bundle game pass ultimate total 559.99",
        "steam deck valve handheld 512gb nvme ssd total 649.00",
        "meta quest 2 128gb vr headset beat saber total 299.99",
        "playstation vr2 horizon call of the mountain bundle total 599.99",
        "dave and busters power card 100 chips appetizers total 55.00",
        "main event entertainment bowling laser tag arcade total 45.00",
        "bowlero amf bowling league night shoes rental total 28.00",
        "topgolf bay rental 2 hours clubs balls total 65.00",
        "puttshack tech mini golf food cocktails total 45.00",
        "escape room the basement horror theme 60 min total 120.00",
        "ax throwing urban axes lanes coaching beer total 45.00",
        "pinball museum free play vintage machines beer total 25.00",
        "barcade classic arcade games craft beer pizza total 60.00",
        "emerson theater indie rock concert tickets merch total 45.00",
        "red rocks amphitheatre colorado summer concert series total 85.00",
        "hollywood bowl los angeles philharmonic picnic total 120.00",
        "madison square garden new york knicks rangers total 185.00",
        "staples center lakers clippers crypto.com arena total 220.00",
        "td garden boston celtics bruins concert total 165.00",
        "united center chicago bulls blackhawks total 175.00",
        "american airlines center dallas mavericks stars total 155.00",
        "chase center golden state warriors concerts total 195.00",
        "crypto.com arena la kings lakers clippers total 210.00",
        "ball arena denver nuggets avalanche total 145.00",
        "footprint center phoenix suns mercury total 135.00",
        "moda center portland trail blazers concerts total 125.00",
        "climate pledge arena seattle kraken concerts total 155.00",
        "t-mobile arena las vegas golden knights ufc total 185.00",
        "msg sphere las vegas u2 residency immersive total 350.00",
    ],
    "Shopping & Lifestyle": [
        "ikea billy bookcase kallax shelf malm bed frame total 345.67",
        "wayfair sectional sofa rug coffee table lamps total 1234.56",
        "crate and barrel leather sofa dining table chairs total 2890.12",
        "williams sonoma le creuset dutch oven knife set total 456.78",
        "west elm mid century modern dresser nightstand total 678.90",
        "pottery barn bedroom set bedding curtains rugs total 1234.56",
        "tj maxx home goods decorative pillows throws candles total 89.45",
        "marshalls kitchen appliances instant pot air fryer total 145.67",
        "ross dress for less luggage sets backpacks travel total 78.90",
        "home goods tjx seasonal decor picture frames vases total 56.78",
        "bed bath beyond sheets towels shower curtains total 123.45",
        "buy buy baby stroller car seat crib bedding total 456.78",
        "container store elfa closet system bins labels total 234.56",
        "michaels arts crafts paint brushes canvases yarn total 67.89",
        "joann fabrics sewing machine fabric thread patterns total 123.45",
        "hobby lobby picture frames floral home decor total 45.67",
        "petco dog food royal canin treats toys grooming total 89.34",
        "petsmart cat litter fountain laser pointer scratching post total 78.56",
        "chewy autoship dog food treats toys free shipping total 123.45",
        "barkbox monthly subscription toys treats chews total 35.00",
        "petco grooming bath nail trim teeth brushing total 65.00",
        "vca animal hospital wellness exam vaccines heartworm total 185.00",
        "banfield pet hospital optimum wellness plan monthly total 45.00",
        "target threshold bedding bath towels storage bins total 78.90",
        "walmart mainstays furniture kitchen cart shelving total 123.45",
        "costco kirkland signature vitamins supplements total 45.67",
        "sam's club member's mark paper towels toilet paper total 34.56",
        "bj's wholesale berkley jensen laundry detergent total 28.90",
        "amazon basics usb cables hdmi batteries hangers total 34.56",
        "amazon essentials t-shirts underwear socks total 45.67",
        "amazon fresh whole foods delivery prime member total 67.89",
        "whole foods market 365 brand pantry staples total 56.78",
        "trader joe's everything but the bagel seasoning total 2.99",
        "aldi simply nature organic produce snacks total 34.56",
        "lidl european bakery cheese chocolate wine total 45.67",
        "save a lot discount groceries household essentials total 23.45",
        "food 4 less kroger banner discount meat produce total 67.89",
        "ralphs kroger california private selection wines total 89.34",
        "fred meyer kroger pacific northwest one stop shop total 123.45",
        "qfc kroger seattle quality food centers total 78.90",
        "king soopers kroger colorado fuel points rewards total 56.78",
        "city market kroger mountain west grocery pharmacy total 67.89",
        "fry's kroger arizona electronics groceries total 123.45",
        "smith's kroger utah idaho gas stations grocery total 89.34",
        "dillons kroger kansas midwest fuel rewards total 56.78",
        "gerbes kroger missouri columbia grocery pharmacy total 45.67",
        "baker's kroger nebraska omaha fuel points total 34.56",
        "owens kroger ohio toledo grocery pharmacy total 67.89",
        "pay less kroger indiana fort wayne fuel rewards total 45.67",
        "jay c kroger indiana seymour grocery pharmacy total 34.56",
        "scott's kroger indiana bloomington fuel points total 56.78",
        "food co kroger california fresno grocery total 67.89",
        "harris teeter kroger north carolina fuel points total 89.34",
        "roundy's kroger wisconsin midwest grocery total 78.90",
        "kroger cincinnati headquarters private label brands total 123.45",
    ],
    "Utilities & Bills": [
        "con edison new york electricity gas monthly bill total 185.67",
        "national grid massachusetts electric gas delivery total 156.78",
        "eversource connecticut new hampshire electric total 134.56",
        "pseg long island new york electric gas total 167.89",
        "pge pacific gas electric california wildfire mitigation total 245.67",
        "sce southern california edison electric wildfire total 198.76",
        "sdge san diego gas electric renewable energy total 145.67",
        "xcel energy colorado minnesota electric gas wind total 123.45",
        "duke energy carolinas florida indiana ohio total 167.89",
        "dominion energy virginia north carolina gas electric total 156.78",
        "southern company georgia alabama mississippi total 189.45",
        "nextera energy florida power light solar batteries total 134.56",
        "verizon fios internet tv phone bundle triple play total 189.99",
        "at&t fiber internet 1gbps unlimited data total 80.00",
        "comcast xfinity internet tv phone x1 dvr total 210.45",
        "charter spectrum internet tv voice mobile total 159.97",
        "cox communications internet tv phone panoramic wifi total 178.99",
        "frontier fiber optic internet 2gbps symmetrical total 149.99",
        "centurylink quantum fiber internet 940mbps total 65.00",
        "windstream kinetic fiber internet 2gbps total 79.99",
        "t-mobile home internet 5g gateway unlimited total 50.00",
        "verizon 5g home internet ultra wideband total 70.00",
        "at&t wireless unlimited elite 5g hotspot total 85.00",
        "verizon wireless unlimited plus 5g nationwide total 90.00",
        "mint mobile 15gb 5g 3 month prepaid total 45.00",
        "visible verizon network unlimited hotspot total 25.00",
        "google fi flexible plan 22gb 5g international total 70.00",
        "consumer cellular at&t t-mobile senior discount total 40.00",
        "cricket wireless at&t network unlimited 5g total 55.00",
        "boost mobile t-mobile network unlimited 5g total 50.00",
        "metro by t-mobile unlimited 5g hotspot total 60.00",
        "xfinity mobile verizon network comcast bundle total 45.00",
        "spectrum mobile verizon network charter bundle total 45.00",
        "waste management trash recycling yard waste monthly total 45.67",
        "republic services garbage recycling compost pickup total 56.78",
        "wm waste management dumpster rental construction total 345.67",
        "city of chicago water sewer garbage quarterly total 123.45",
        "nyc dep water sewer wastewater treatment quarterly total 234.56",
        "la dwp water power trash monthly combined total 156.78",
        "houston public works water wastewater drainage total 89.45",
        "phoenix water services desert conservation tiered total 67.89",
        "philadelphia water department stormwater fee total 45.67",
        "san antonio water system edwards aquifer conservation total 78.90",
        "san diego public utilities water wastewater stormwater total 123.45",
        "dallas water utilities conservation pricing tiers total 89.45",
        "austin energy water wastewater electric combined total 156.78",
        "fort worth water department conservation rebates total 67.89",
    ],
    "Education": [
        "university of california berkeley tuition fees fall 2024 total 14226.50",
        "stanford university graduate tuition quarterly total 18500.00",
        "mit massachusetts institute technology tuition semester total 27755.00",
        "harvard college undergraduate tuition room board total 54002.00",
        "yale university new haven connecticut tuition total 62250.00",
        "princeton university new jersey tuition financial aid total 57410.00",
        "columbia university new york city tuition fees total 65524.00",
        "university of pennsylvania philadelphia tuition total 63452.00",
        "brown university providence rhode island tuition total 65146.00",
        "dartmouth college hanover new hampshire tuition total 62430.00",
        "cornell university ithaca new york tuition total 63200.00",
        "university of chicago tuition fees quarterly total 62940.00",
        "northwestern university evanston illinois tuition total 63468.00",
        "duke university durham north carolina tuition total 63054.00",
        "vanderbilt university nashville tennessee tuition total 60348.00",
        "rice university houston texas tuition total 54960.00",
        "washington university st louis missouri tuition total 62982.00",
        "emory university atlanta georgia tuition total 57948.00",
        "georgetown university washington dc tuition total 62052.00",
        "university of notre dame indiana tuition total 60301.00",
        "carnegie mellon university pittsburgh tuition total 62260.00",
        "new york university manhattan tuition fees total 58168.00",
        "university of michigan ann arbor out of state total 57273.00",
        "ucla los angeles tuition fees non resident total 46326.00",
        "uc berkeley tuition fees non resident total 48574.00",
        "uc san diego la jolla tuition non resident total 47542.00",
        "uc santa barbara tuition non resident total 47346.00",
        "uc irvine tuition non resident total 47142.00",
        "uc davis tuition non resident total 46938.00",
        "uc santa cruz tuition non resident total 46734.00",
        "uc riverside tuition non resident total 46530.00",
        "uc merced tuition non resident total 46326.00",
        "community college city college san francisco total 1288.00",
        "santa monica college tuition fees per unit total 1380.00",
        "pasadena city college tuition fees non resident total 2850.00",
        "de anza college cupertino tuition fees total 1584.00",
        "foothill college los altos hills tuition total 1584.00",
        "diablo valley college pleasant hill tuition total 1380.00",
        "orange coast college costa mesa tuition total 1380.00",
        "saddleback college mission viejo tuition total 1380.00",
        "irvine valley college irvine tuition total 1380.00",
        "fullerton college fullerton tuition total 1380.00",
        "cypress college cypress tuition total 1380.00",
        "golden west college huntington beach tuition total 1380.00",
        "coastline college fountain valley tuition total 1380.00",
        "santiago canyon college orange tuition total 1380.00",
        "coursera google data analytics professional certificate total 39.00",
        "edx harvard cs50 introduction computer science verified total 199.00",
        "udemy complete python bootcamp zero to hero total 19.99",
        "pluralsight technology skills subscription monthly total 29.00",
        "linkedin learning linkedin premium career monthly total 39.99",
        "skillshare creative classes unlimited monthly total 32.00",
        "masterclass annual membership all access total 180.00",
        "brilliant premium stem interactive learning annual total 149.00",
        "datacamp data science ai subscription monthly total 25.00",
        "codecademy pro interactive coding monthly total 39.99",
        "freecodecamp verified certifications free total 0.00",
        "khan academy free world class education total 0.00",
        "mit opencourseware free course materials total 0.00",
        "stanford online free courses engineering total 0.00",
        "harvard online cs50 edx verified certificate total 199.00",
        "berkeley online data science microsoft professional total 499.00",
    ],
    "Travel": [
        "delta air lines atlanta to los angeles first class total 895.00",
        "american airlines dallas to miami business class total 645.00",
        "united airlines chicago to san francisco economy plus total 425.00",
        "southwest airlines dallas to las vegas wanna get away total 189.00",
        "jetblue new york to fort lauderdale mint suites total 599.00",
        "alaska airlines seattle to anchorage first class total 789.00",
        "hawaiian airlines honolulu to kahului main cabin total 145.00",
        "spirit airlines las vegas to orlando bare fare total 89.00",
        "frontier airlines denver to phoenix the works bundle total 159.00",
        "allegiant air small cities leisure destinations total 125.00",
        "sun country minneapolis to cancun economy total 345.00",
        "breeze airways charleston to tampa nice bundle total 179.00",
        "air canada toronto to vancouver business class total 895.00",
        "westjet calgary to toronto premium economy total 445.00",
        "british airways london to new york first class total 4500.00",
        "lufthansa frankfurt to munich business class total 1200.00",
        "air france paris to nice la premiere total 3500.00",
        "klm amsterdam to barcelona economy comfort total 285.00",
        "emirates dubai to london first class suites total 8500.00",
        "qatar airways doha to tokyo qsuite business total 5500.00",
        "singapore airlines singapore to new york suites total 12000.00",
        "cathay pacific hong kong to london first class total 9500.00",
        "ana all nippon airways tokyo to sapporo first total 1200.00",
        "japan airlines tokyo to osaka first class total 850.00",
        "qantas sydney to melbourne business class total 1200.00",
        "air new zealand auckland to wellington premium total 450.00",
        "marriott bonvoy bonvoy boundless credit card annual fee total 250.00",
        "hilton honors aspire amex annual fee resort credit total 450.00",
        "hyatt world of hyatt chase annual fee free nights total 250.00",
        "ihg one rewards premier chase annual fee total 99.00",
        "wyndham rewards earner business annual fee total 95.00",
        "choice privileges mastercard annual fee total 95.00",
        "best western rewards mastercard annual fee total 0.00",
        "radisson rewards americas visa annual fee total 65.00",
        "accor live limitless platinum status benefits total 0.00",
        "four seasons preferred partner amenities credit total 0.00",
        "ritz-carlton rewards marriott bonvoy elite total 0.00",
        "st. regis marriott bonvoy titanium elite total 0.00",
        "w hotels marriott bonvoy platinum elite total 0.00",
        "edition hotels marriott bonvoy platinum total 0.00",
        "luxury collection marriott bonvoy ambassador total 0.00",
        "tribute portfolio marriott bonvoy platinum total 0.00",
        "design hotels marriott bonvoy platinum total 0.00",
        "airbnb entire home los angeles 5 nights cleaning fee total 1250.00",
        "vrbo vacation rental orlando 7 nights resort fee total 2100.00",
        "booking.com hotel amsterdam 3 nights breakfast total 675.00",
        "expedia flight hotel package cancun all inclusive total 1850.00",
        "kayak search engine metasearch no booking fees total 0.00",
        "skyscanner flight comparison best price guarantee total 0.00",
        "google flights price tracking alerts calendar total 0.00",
        "hopper price prediction freeze price watch total 0.00",
        "scott's cheap flights mistake fare alerts premium total 49.00",
        "going flight deals international domestic economy total 49.00",
        "secret flying error fares flash deals free total 0.00",
        "the flight deal curated deals mistake fares total 0.00",
        "airfarewatchdog fare alerts human verified total 0.00",
        "travelzoo top 20 travel deals weekly newsletter total 0.00",
        "groupon getaways travel packages local experiences total 299.00",
        "living social escapes travel deals spa dining total 199.00",
        "travelzoo local deals staycation spa dining total 89.00",
        "expedia rewards points free nights elite status total 0.00",
        "hotels.com rewards 10 nights free 1 night total 0.00",
        "booking.com genius loyalty program discounts total 0.00",
        "priceline express deals opaque booking savings total 189.00",
        "hotwire hot rates opaque hotel car rental total 159.00",
        "tripadvisor reviews forums things to do book total 0.00",
        "lonely planet guidebooks phrasebooks travel advice total 29.99",
        "rick steves europe guidebooks tours radio total 24.99",
        "fodor's travel guides recommendations bookings total 19.99",
        "frommer's budget travel guidebooks itineraries total 18.99",
        "rough guides off the beaten path adventures total 22.99",
        "bradt guides wildlife conservation cultural travel total 24.99",
        "moon travel guides independent outdoor adventure total 19.99",
        "national geographic traveler photography storytelling total 19.99",
        "conde nast traveler luxury hotels spas dining total 19.99",
        "travel + leisure world's best awards readers choice total 0.00",
        "departures magazine amex platinum card members total 0.00",
        "afara magazine united airlines hemispheres total 0.00",
        "delta sky magazine delta air lines skymiles total 0.00",
        "american way american airlines advantage total 0.00",
        "united hemisphere united airlines mileageplus total 0.00",
        "southwest the magazine southwest airlines rapid rewards total 0.00",
        "jetblue mint magazine jetblue trueblue total 0.00",
        "alaska beyond alaska airlines mileage plan total 0.00",
        "hawaiian airlines hana hou hawaiianmiles total 0.00",
    ],
    "Personal Care": [
        "supercuts haircut men's wash cut style total 28.00",
        "great clips haircut women's layers blowout total 32.00",
        "sport clips mvp experience hot towel massage total 35.00",
        "fantastic sams haircut color highlights total 85.00",
        "hair cuttery express color cut style total 65.00",
        "drybar blowout wash blow dry curls total 49.00",
        "blowbar blowout extensions treatments total 55.00",
        "ulta beauty haircut color treatment products total 120.00",
        "sephora makeup application skincare consultation total 75.00",
        "mac cosmetics pro makeup lesson 90 min total 90.00",
        "bobbi brown makeup artist application lesson total 60.00",
        "laura mercier flawless face makeup lesson total 75.00",
        "charlotte tilbury magic cream pillow talk total 65.00",
        "nars orgasm blush radiant creamy concealer total 55.00",
        "too faced better than sex mascara born this way total 50.00",
        "urban decay naked eyeshadow palette setting spray total 85.00",
        "anastasia beverly hills brow wiz dipbrow pomade total 48.00",
        "benefit cosmetics they're real mascara porefessional total 52.00",
        "tarte shape tape concealer amazonian clay foundation total 65.00",
        "fenty beauty pro filtr foundation gloss bomb total 58.00",
        "rare beauty liquid touch foundation blush total 48.00",
        "glossier boy brow cloud paint balm dotcom total 38.00",
        "drunk elephant protini moisturizer c-firma serum total 120.00",
        "the ordinary niacinamide zinc hyaluronic acid total 28.00",
        "cera ve hydrating cleanser moisturizer sunscreen total 35.00",
        "la roche posay anthelios sunscreen cicaplast total 45.00",
        "neutrogena hydro boost retinol sunscreen total 38.00",
        "olay regenerist retinol vitamin c peptide total 42.00",
        "l'oreal revitalift hyaluronic acid glycolic total 35.00",
        "roc retinol corrections eye cream night cream total 45.00",
        "neutrogena rapid wrinkle repair serum cream total 38.00",
        "aveeno daily moisturizing lotion eczema therapy total 25.00",
        "eucerin advanced repair cream urea ceramides total 28.00",
        "cetaphil gentle cleanser moisturizing cream total 22.00",
        "vanicream gentle cleanser moisturizing cream total 18.00",
        "aquaphor healing ointment advanced therapy total 15.00",
        "vaseline petroleum jelly healing jelly original total 8.00",
        "nivea creme original tin blue tin total 12.00",
        "pond's cold cream cleanser classic scent total 10.00",
        "cold cream cleanser makeup remover moisturizer total 15.00",
        "bioderma sensibio h2o micellar water total 18.00",
        "garnier micellar water cleanser waterproof total 12.00",
        "simple kind to skin micellar water wipes total 10.00",
        "neutrogena makeup remover wipes cleansing towelettes total 12.00",
        "planet fitness classic membership judgment free zone total 10.00",
        "la fitness signature club multi state access total 39.99",
        "24 hour fitness sport super sport ultra sport total 49.99",
        "equinox luxury fitness clubs spa soulcycle total 200.00",
        "soulcycle indoor cycling classes packages total 36.00",
        "flywheel sports indoor cycling torqboard total 34.00",
        "orange theory fitness heart rate intervals total 159.00",
        "f45 training functional 45 min hiit total 189.00",
        "barre3 ballet inspired fitness online studio total 149.00",
        "pure barre ballet barre fitness classes total 169.00",
        "the barre code cardio strength empowerment total 159.00",
        "yogaworks vinyasa flow hot yoga sculpture total 179.00",
        "corepower yoga sculpt hot power yoga total 169.00",
        "modo yoga hot yoga community accessibility total 159.00",
        "yoga six hot power slow flow yin total 149.00",
        "club pilates reformer pilates classes total 189.00",
        "solidcore pilates inspired strength 50 min total 199.00",
        "pilates proworks reformer tower chair total 179.00",
        "massage envy massage facial stretch monthly total 99.00",
        "hand and stone massage facial hair removal total 89.00",
        "elements massage therapeutic customized massage total 95.00",
        "massage heights therapeutic massage elevation total 85.00",
        "spa week discounted spa treatments limited time total 49.00",
        "spa finder gift cards wellness experiences total 100.00",
        "mindbody fitness wellness software booking total 0.00",
        "classpass fitness classes studios credits monthly total 79.00",
        "gympass corporate wellness network gyms studios total 0.00",
        "peerfit corporate fitness wellness marketplace total 0.00",
        "fiton digital fitness workouts meditation free total 0.00",
        "nike training club free workouts premium total 0.00",
        "apple fitness plus subscription apple watch total 9.99",
        "peloton digital app bike tread guide classes total 12.99",
        "beachbody on demand streaming workouts nutrition total 15.99",
        "daily burn streaming fitness yoga hiit total 14.95",
        "obé fitness live on demand classes total 27.00",
        "alo moves yoga fitness meditation annual total 199.00",
        "glo yoga meditation pilates online annual total 240.00",
        "yoga international online yoga meditation anatomy total 180.00",
        "ekhart yoga online yoga meditation therapy total 140.00",
        "do yoga with me free online yoga classes total 0.00",
        "fightmaster yoga free youtube yoga classes total 0.00",
        "yoga with adriene free youtube yoga community total 0.00",
        "boho beautiful yoga pilates travel free total 0.00",
        "saturno movement yoga mobility free total 0.00",
        "movement for modern life yoga pilates free trial total 0.00",
        "the yoga collective online yoga community total 0.00",
    ],
    "Other": [
        "post office priority mail flat rate box shipping total 18.95",
        "ups ground shipping package tracking insurance total 15.67",
        "fedex express overnight 2-day shipping total 35.45",
        "dhl international express customs duties total 45.89",
        "usps forever stamps booklet 20 stamps total 13.60",
        "stamps.com monthly subscription printing labels total 17.99",
        "shippo shipping software multi-carrier labels total 10.00",
        "shipstation order management shipping automation total 79.00",
        "ordoro inventory management shipping dropshipping total 299.00",
        "shipping easy ecommerce shipping automation total 29.00",
        "dry cleaning laundry shirts pants suits dresses total 45.67",
        "wash dry fold laundry service pound wash fold total 28.90",
        "laundromat self service quarters detergent softener total 15.00",
        "tide cleaners dry cleaning pickup delivery total 35.00",
        "zips cleaners express dry cleaning same day total 28.00",
        "martinizing dry cleaning eco-friendly green total 32.00",
        "cd one price cleaners shirts pants dresses total 25.00",
        "coin laundry self serve wash dry fold total 20.00",
        "speed queen commercial laundry equipment total 15000.00",
        "maytag commercial laundry washer dryer total 3500.00",
        "whirlpool commercial laundry stackable total 2800.00",
        "electrolux professional laundry hospital hotel total 12000.00",
        "uni first uniform rental laundry service total 45.00",
        "cintas uniform rental facility services first aid total 65.00",
        "arament uniform rental career apparel total 55.00",
        "g&k services uniform rental shop towels mats total 48.00",
        "prudent overall supply uniform rental total 42.00",
        "city wide maintenance janitorial cleaning total 185.00",
        "janipro commercial cleaning franchise opportunities total 25000.00",
        "janiking commercial cleaning regional support total 15000.00",
        "coverall health based cleaning system franchise total 20000.00",
        "vanguard cleaning systems commercial janitorial total 18000.00",
        "stratus building solutions green cleaning franchise total 15000.00",
        "anago cleaning systems master franchise support total 25000.00",
        "jani king commercial cleaning hospital school total 15000.00",
        "service master clean disaster restoration cleaning total 5000.00",
        "servpro fire water damage restoration cleanup total 8500.00",
        "belfor property restoration disaster recovery total 15000.00",
        "paul davis restoration emergency services total 12000.00",
        "rainbow international restoration cleaning franchise total 20000.00",
        "puroclean property damage restoration franchise total 18000.00",
        "911 restoration franchise emergency services total 20000.00",
        "steamatic restoration cleaning franchise opportunities total 15000.00",
        "coit cleaning restoration carpet upholstery drapery total 285.00",
        "stanley steemer carpet cleaning upholstery tile total 189.00",
        "chem dry carpet cleaning hot carbonating extraction total 159.00",
        "oxy fresh carpet cleaning oxygenated cleaning total 149.00",
        "zerorez carpet cleaning empowered water technology total 169.00",
        "heaven's best carpet cleaning low moisture total 139.00",
        "citrus fresh carpet cleaning natural citrus total 149.00",
        "green choice carpet cleaning eco friendly non toxic total 159.00",
        "all green carpet cleaning environmentally safe total 149.00",
        "american carpet cleaning family owned operated total 139.00",
        "pet supply plus dog cat food toys treats total 67.89",
        "pet supermarket premium pet food supplies total 56.78",
        "pet sense tractor supply pet food supplies total 45.67",
        "tractor supply co rural lifestyle pet farm total 89.34",
        "rural king farm home tractor equipment pet total 78.90",
        "orr's farm supply pet feed seed fertilizer total 56.78",
        "southern states cooperative farm fuel pet total 67.89",
        "agway farm home garden pet supplies total 45.67",
        "blue seal feeds farm pet garden supplies total 56.78",
        "poulin grain animal nutrition equine pet total 78.90",
        "nutrena feeds cargill animal nutrition equine total 89.34",
        "purina animal nutrition land o'lakes equine pet total 67.89",
        "cargill animal nutrition provimi equine pet total 78.90",
        "land o'lakes purina feed animal nutrition total 89.34",
        "dmo feeds animal nutrition equine pet farm total 56.78",
        "kent nutrition group blue seal feeds animal total 67.89",
        "tribute equine nutrition premium horse feed total 45.67",
        "progressive nutrition equine supplements horse total 56.78",
        "platinum performance equine wellness supplements total 78.90",
        "smartpak equine supplements tack apparel total 89.34",
        "valley vet supply horse pet livestock supplies total 67.89",
        "jeffers equine pet livestock supplies catalog total 56.78",
        "stateline tack horse supplies saddles bridles total 89.34",
        "dover saddlery english western riding apparel total 123.45",
        "schneider saddlery dressage hunter jumper total 156.78",
        "mary's tack and feed western english riding total 89.34",
        "state line tack horse supplies saddles bridles total 89.34",
        "horse.com equine supplies tack apparel gifts total 78.90",
        "smartpak equine horse supplements tack apparel total 89.34",
        "dover saddlery horse tack riding apparel gifts total 123.45",
        "schneider saddlery dressage hunter jumper eventing total 156.78",
    ],
}

# Additional simple keyword-based examples for backward compatibility with tests
_SIMPLE_EXAMPLES = {
    "Groceries": [
        "supermarket vegetables milk bread groceries",
        "grocery store food shopping weekly",
    ],
    "Clothing & Apparel": [
        "department store jeans headphones",
        "clothing shoes apparel fashion",
    ],
    "Food & Dining": [
        "dominos pizza garlic bread pepsi",
        "restaurant cafe lunch dinner coffee",
    ],
    "Electronics": [
        "apple laptop charger headphones",
        "best buy phone computer accessories",
    ],
    "Healthcare & Pharmacy": [
        "pharmacy prescription medicine refill",
        "cvs walgreens pharmacy healthcare",
    ],
    "Transportation": [
        "train subway bus fare commute",
        "uber lyft taxi ride transport",
    ],
    "Fuel": [
        "gas station gasoline petrol fill-up",
        "shell bp exxon chevron fuel",
    ],
    "Entertainment": [
        "netflix spotify streaming subscription",
        "cinema movie concert ticket",
    ],
    "Shopping & Lifestyle": [
        "department store shopping retail purchase",
        "amazon online shopping electronics",
    ],
    "Utilities & Bills": [
        "electric utility monthly power bill",
        "internet phone cable utility payment",
    ],
    "Education": [
        "university tuition textbook course",
        "school college education learning",
    ],
    "Travel": [
        "hotel flight airfare vacation booking",
        "travel airline hotel vacation",
    ],
    "Personal Care": [
        "gym fitness membership yoga",
        "haircut salon spa massage",
    ],
    "Other": [
        "general miscellaneous other uncategorized",
        "post office shipping mail package",
        "random unknown items xyz",
        "random store purchase unknown items xyz",
        "mystery shop buy stuff things",
        "unknown merchant purchase various",
        "miscellaneous retail buy random",
    ],
}


def _create_source_tracking(examples_dict: dict[str, list[str]]) -> list[dict]:
    sources = []
    for category, examples in examples_dict.items():
        for idx, example in enumerate(examples):
            sources.append({
                "text": example,
                "category": category,
                "source_id": f"{category}_{idx}",
                "is_synthetic": True,
            })
    return sources


_SOURCES = _create_source_tracking(_REALISTIC_EXAMPLES)


def _create_splits(
    sources: list[dict],
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = RANDOM_STATE,
) -> tuple[list[dict], list[dict], list[dict]]:
    texts = [s["text"] for s in sources]
    labels = [s["category"] for s in sources]
    source_ids = [s["source_id"] for s in sources]

    train_val_texts, test_texts, train_val_labels, test_labels, train_val_ids, test_ids = train_test_split(
        texts, labels, source_ids,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )

    val_ratio = val_size / (1 - test_size)
    train_texts, val_texts, train_labels, val_labels, train_ids, val_ids = train_test_split(
        train_val_texts, train_val_labels, train_val_ids,
        test_size=val_ratio,
        random_state=random_state,
        stratify=train_val_labels,
    )

    train_sources = [s for s in sources if s["source_id"] in train_ids]
    val_sources = [s for s in sources if s["source_id"] in val_ids]
    test_sources = [s for s in sources if s["source_id"] in test_ids]

    return train_sources, val_sources, test_sources


_TRAIN_SOURCES, _VAL_SOURCES, _TEST_SOURCES = _create_splits(_SOURCES)


def _get_training_data(
    corrections: tuple[tuple[str, str], ...] = (),
    include_synthetic: bool = True,
) -> tuple[list[str], list[str]]:
    texts = []
    labels = []

    if include_synthetic:
        for s in _TRAIN_SOURCES:
            texts.append(s["text"])
            labels.append(s["category"])

        # Add simple keyword examples for backward compatibility
        for category, examples in _SIMPLE_EXAMPLES.items():
            texts.extend(examples)
            labels.extend([category] * len(examples))

    for text, category in corrections:
        if category in CATEGORIES and text.strip():
            texts.append(text)
            labels.append(category)

    return texts, labels


def _get_validation_data() -> tuple[list[str], list[str]]:
    texts = [s["text"] for s in _VAL_SOURCES]
    labels = [s["category"] for s in _VAL_SOURCES]
    return texts, labels


def _get_test_data() -> tuple[list[str], list[str]]:
    texts = [s["text"] for s in _TEST_SOURCES]
    labels = [s["category"] for s in _TEST_SOURCES]
    return texts, labels


def _word_tfidf_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 3),
            strip_accents="unicode",
            sublinear_tf=True,
            min_df=2,
            max_df=0.9,
            analyzer="word",
        )),
    ])


def _char_tfidf_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(3, 6),
            strip_accents="unicode",
            sublinear_tf=True,
            min_df=2,
            max_df=0.9,
            analyzer="char_wb",
        )),
    ])


def _combined_feature_union() -> FeatureUnion:
    return FeatureUnion([
        ("word_tfidf", _word_tfidf_pipeline()),
        ("char_tfidf", _char_tfidf_pipeline()),
    ])


def _best_model_pipeline() -> Pipeline:
    """Best performing pipeline: MLP with combined word+char features."""
    return Pipeline([
        ("features", _combined_feature_union()),
        ("model", MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            solver="adam",
            alpha=0.001,
            batch_size=64,
            learning_rate_init=0.001,
            max_iter=500,
            random_state=RANDOM_STATE,
            early_stopping=False,
        )),
    ])


def _logistic_combined_pipeline() -> Pipeline:
    """Logistic Regression with combined features (backup)."""
    return Pipeline([
        ("features", _combined_feature_union()),
        ("model", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            C=1.0,
            random_state=RANDOM_STATE,
            solver="lbfgs",
        )),
    ])


@lru_cache(maxsize=16)
def _load_or_train_models(
    corrections: tuple[tuple[str, str], ...]
) -> tuple[Pipeline, Pipeline]:
    """Load or train the primary and backup models."""
    global _ACTIVE_MODEL_NAME
    saved_templates = None
    if MODEL_PATH.is_file():
        try:
            saved = joblib.load(MODEL_PATH)
        except (OSError, ValueError, EOFError) as exc:
            raise RuntimeError(f"Could not load persisted models: {exc}") from exc
        if not isinstance(saved, dict) or saved.get("version") not in (MODEL_VERSION, MODEL_VERSION + 1):
            raise RuntimeError("Persisted models have unsupported format or outdated version.")
        selection = saved.get("selection") or {}
        _ACTIVE_MODEL_NAME = selection.get("family", "MLP")
        if not corrections:
            return saved["primary"], saved["backup"]
        saved_templates = (saved["primary"], saved["backup"])

    train_texts, train_labels = _get_training_data(corrections)

    if saved_templates:
        primary, backup = clone(saved_templates[0]), clone(saved_templates[1])
    else:
        primary = _best_model_pipeline()
        backup = _logistic_combined_pipeline()
        _ACTIVE_MODEL_NAME = "MLP"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        primary.fit(train_texts, train_labels)
        backup.fit(train_texts, train_labels)

    if not corrections:
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        try:
            joblib.dump(
                {"version": MODEL_VERSION, "primary": primary, "backup": backup},
                MODEL_PATH,
            )
        except OSError as exc:
            raise RuntimeError(f"Could not persist models: {exc}") from exc

    return primary, backup


def evaluate_classifiers(refresh: bool = False) -> dict[str, dict[str, Any]]:
    """Evaluate classifiers on held-out test set."""
    train_texts, train_labels = _get_training_data()
    test_texts, test_labels = _get_test_data()

    primary = _best_model_pipeline()
    backup = _logistic_combined_pipeline()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        primary.fit(train_texts, train_labels)
        backup.fit(train_texts, train_labels)

    results = {}
    for name, model in [("mlp_combined", primary), ("lr_combined", backup)]:
        predictions = model.predict(test_texts)
        precision, recall, f1, _ = precision_recall_fscore_support(
            test_labels, predictions, labels=CATEGORIES, average="macro", zero_division=0
        )
        results[name] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "confusion_matrix": confusion_matrix(test_labels, predictions, labels=CATEGORIES).tolist(),
            "labels": list(CATEGORIES),
            "test_samples": len(test_labels),
            "classification_report": _sklearn_classification_report(test_labels, predictions, labels=CATEGORIES, zero_division=0, output_dict=True),
        }
    return results


def classification_report(refresh: bool = False) -> dict[str, Any]:
    """Compatibility view over the validation-selected, untouched-test report."""
    from .ml_evaluation import evaluate_model_suite

    report = evaluate_model_suite()
    test = report["test"]
    report["split"]["method"] = (
        "stratified split of original synthetic examples before training-only examples; no augmentation"
    )
    report["final_untouched_test"] = {
        "test_samples": test["samples"],
        "f1": test["macro_f1"],
        "confusion_matrix": test["confusion_matrix"],
        "precision": test["macro_precision"],
        "recall": test["macro_recall"],
        "weighted_f1": test["weighted_f1"],
    }
    report["models"] = {
        "logistic_regression": {"selection_basis": "validation only"},
        "mlp_neural_network": {"selection_basis": "validation only"},
    }
    return report


def _predict(model: Pipeline, text: str) -> tuple[str, float]:
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba([text])[0]
        best = int(np.argmax(probabilities))
        return str(model.classes_[best]), float(probabilities[best])
    scores = np.asarray(model.decision_function([text])[0], dtype=float)
    shifted = scores - np.max(scores)
    scores = np.exp(shifted) / np.exp(shifted).sum()
    best = int(np.argmax(scores))
    return str(model.classes_[best]), float(scores[best])


def _extract_explanation(text: str, predicted_category: str) -> str:
    text_lower = text.lower()
    category_keywords = {
        "Groceries": ["grocery", "market", "supermarket", "produce", "organic", "milk", "bread", "eggs", "cheese", "meat", "chicken", "beef", "vegetable", "fruit", "rice", "pasta", "aldi", "safeway", "kroger", "publix", "wegmans", "whole foods", "trader joes", "costco", "walmart grocery", "heb", "meijer", "winco", "sprouts", "fresh thyme"],
        "Clothing & Apparel": ["shirt", "jeans", "dress", "blazer", "heels", "handbag", "jewelry", "sneakers", "boots", "jacket", "coat", "sweater", "cardigan", "leggings", "pajamas", "underwear", "socks", "scarf", "gloves", "hat", "belt", "macys", "nordstrom", "gap", "old navy", "j crew", "banana republic", "uniqlo", "h&m", "zara", "target clothing", "walmart george", "kohls", "tj maxx", "marshalls", "ross", "dsw", "famous footwear", "foot locker", "finish line", "journeys", "urban outfitters", "american eagle", "aerie", "victorias secret", "lululemon", "athleta", "under armour", "patagonia", "north face", "columbia", "rei", "eddie bauer", "lands end", "ll bean", "carhartt", "dickies", "red wing", "timberland", "dr martens", "ugg"],
        "Food & Dining": ["starbucks", "mcdonalds", "chipotle", "subway", "panera", "dominos", "pizza hut", "papa johns", "chick fil a", "popeyes", "kfc", "taco bell", "wendys", "burger king", "five guys", "shake shack", "in n out", "whataburger", "culvers", "freddys", "panda express", "qdoaba", "moe's", "cafe rio", "olive garden", "red lobster", "texas roadhouse", "outback", "longhorn", "applebees", "chilis", "tgi fridays", "buffalo wild wings", "hometown buffet", "golden corral", "cracker barrel", "dennys", "ihop", "waffle house", "first watch", "magnolia bakery", "levain", "insomnia cookies", "crumbly", "latte", "croissant", "sandwich", "burger", "fries", "nuggets", "pizza", "burrito", "bowl", "guacamole", "chips", "salsa"],
        "Electronics": ["macbook", "iphone", "ipad", "apple store", "best buy", "micro center", "newegg", "b&h", "sony", "playstation", "xbox", "nintendo", "surface", "samsung galaxy", "pixel", "dell xps", "lenovo thinkpad", "hp spectre", "asus rog", "msi", "razer", "lg ultragear", "samsung odyssey", "dell ultrasharp", "logitech", "keychron", "steelseries", "wh-1000xm5", "bose", "airpods", "galaxy buds", "jabra", "anker", "belkin", "caldigit", "owc", "samsung t9", "wd black", "seagate", "synology", "eero", "ubiquiti", "roku", "apple tv", "nvidia shield", "meta quest", "valve index", "steam deck", "rog ally", "legion go", "rtx", "nvidia", "amd", "ryzen", "intel", "cpu", "gpu", "ssd", "ram", "monitor", "keyboard", "mouse", "headphones", "earbuds", "charger", "dock", "hub", "wifi", "mesh", "vr", "handheld"],
        "Healthcare & Pharmacy": ["cvs", "walgreens", "rite aid", "pharmacy", "prescription", "copay", "flu shot", "immunization", "blood pressure", "minute clinic", "strep test", "contact lens", "express scripts", "kaiser", "lab work", "dentist", "cleaning", "x-rays", "fluoride", "orthodontist", "invisalign", "optometrist", "eye exam", "glasses", "frames", "warby parker", "zenni", "costco optical", "walmart vision", "target optical", "vitamin", "supplement", "protein", "probiotics", "multivitamin", "magnesium", "collagen", "omega-3", "compounded", "urgent care", "covid test", "occupational health", "drug screen", "patient first", "medexpress", "nextcare", "fastmed", "care spot", "hca", "tenet", "universal health", "ascension", "providence", "dignity", "common spirit", "trinity", "catholic health", "baylor", "memorial", "prescription", "amoxicillin", "antibiotic", "epipen", "allergy", "ear infection"],
        "Transportation": ["uber", "lyft", "taxi", "cab", "yellow cab", "nyc taxi", "chicago taxi", "la taxi", "dc taxi", "mbta", "subway", "metrocard", "cta", "ventra", "smartrip", "muni", "clipper", "bart", "orca", "trimet", "rtd", "amtrak", "northeast regional", "acela", "california zephyr", "greyhound", "megabus", "flixtrain", "eurail", "japan rail", "london underground", "oyster", "paris metro", "navigo", "tokyo metro", "pasmo", "suica", "uber freight", "convoy", "jb hunt", "schneider", "swift", "werner", "knight swift"],
        "Fuel": ["shell", "bp", "exxon", "mobil", "chevron", "speedway", "circle k", "7-eleven", "wawa", "sheetz", "quiktrip", "costco gas", "sam's club", "bj's", "pilot", "flying j", "love's", "ta petro", "kwik trip", "kwik star", "casey's", "kum & go", "maverik", "holiday", "raceway", "race trac", "thorntons", "getgo", "marathon", "sunoco", "citgo", "valero", "phillips 66", "conoco", "76", "arco", "amps", "chargepoint", "evgo", "tesla supercharger", "electrify america", "blink", "volta", "premium", "diesel", "unleaded", "octane", "gallons", "ev charging", "level 2", "dc fast", "kwh"],
        "Entertainment": ["amc", "regal", "cinemark", "alamo", "drafthouse", "netflix", "disney plus", "hulu", "espn", "hbo max", "apple tv", "paramount plus", "showtime", "peacock", "spotify", "apple music", "amazon music", "youtube premium", "sirius xm", "audible", "kindle unlimited", "nintendo switch", "playstation 5", "xbox series x", "steam deck", "meta quest", "playstation vr2", "dave and busters", "main event", "bowlero", "topgolf", "puttshack", "escape room", "ax throwing", "pinball museum", "barcade", "emerson theater", "red rocks", "hollywood bowl", "madison square garden", "staples center", "td garden", "united center", "american airlines center", "chase center", "crypto.com arena", "ball arena", "footprint center", "moda center", "climate pledge arena", "t-mobile arena", "msg sphere", "concert", "tickets", "merch", "popcorn", "soda", "movie", "cinema", "imax", "dolby", "streaming", "subscription", "game pass"],
        "Shopping & Lifestyle": ["ikea", "wayfair", "crate and barrel", "williams sonoma", "west elm", "pottery barn", "tj maxx", "marshalls", "ross", "home goods", "bed bath beyond", "buy buy baby", "container store", "michaels", "joann", "hobby lobby", "petco", "petsmart", "chewy", "barkbox", "vca", "banfield", "target threshold", "walmart mainstays", "costco kirkland", "sam's club", "bj's wholesale", "amazon basics", "amazon essentials", "amazon fresh", "whole foods 365", "trader joe's", "aldi", "lidl", "save a lot", "food 4 less", "ralphs", "fred meyer", "qfc", "king soopers", "city market", "fry's", "smith's", "dillons", "gerbes", "baker's", "owens", "pay less", "jay c", "scott's", "food co", "harris teeter", "roundy's", "kroger", "furniture", "sofa", "rug", "lamps", "bedding", "towels", "storage", "appliances", "instant pot", "air fryer", "luggage", "backpack", "stroller", "car seat", "crib", "closet", "paint", "brushes", "canvases", "yarn", "sewing", "fabric", "frames", "floral", "decor", "dog food", "cat litter", "fountain", "laser pointer", "scratching post", "grooming", "wellness exam", "vaccines", "heartworm"],
        "Utilities & Bills": ["con edison", "national grid", "eversource", "pseg", "pge", "sce", "sdge", "xcel energy", "duke energy", "dominion energy", "southern company", "nextera energy", "verizon fios", "at&t fiber", "comcast", "xfinity", "charter spectrum", "cox communications", "frontier", "centurylink", "quantum fiber", "windstream", "kinetic", "t-mobile home internet", "verizon 5g home", "at&t wireless", "verizon wireless", "mint mobile", "visible", "google fi", "consumer cellular", "cricket wireless", "boost mobile", "metro by t-mobile", "xfinity mobile", "spectrum mobile", "waste management", "republic services", "city of chicago", "nyc dep", "la dwp", "houston public works", "phoenix water", "philadelphia water", "san diego public utilities", "dallas water", "austin energy", "fort worth water", "electricity", "gas", "internet", "phone", "water", "sewer", "trash", "garbage", "recycling", "monthly bill", "broadband", "cellular", "wireless", "unlimited", "hotspot", "fiber", "5g", "plan", "prepaid", "bundle", "triple play", "x1 dvr", "panoramic wifi"],
        "Education": ["university", "college", "tuition", "fees", "room", "board", "stanford", "mit", "harvard", "yale", "princeton", "columbia", "pennsylvania", "brown", "dartmouth", "cornell", "chicago", "northwestern", "duke", "vanderbilt", "rice", "washington university", "emory", "georgetown", "notre dame", "carnegie mellon", "nyu", "michigan", "ucla", "uc berkeley", "uc san diego", "uc santa barbara", "uc irvine", "uc davis", "uc santa cruz", "uc riverside", "uc merced", "community college", "city college", "santa monica college", "pasadena city college", "de anza", "foothill", "diablo valley", "orange coast", "saddleback", "irvine valley", "fullerton", "cypress", "golden west", "coastline", "santiago canyon", "coursera", "edx", "udemy", "pluralsight", "linkedin learning", "skillshare", "masterclass", "brilliant", "datacamp", "codecademy", "freecodecamp", "khan academy", "mit opencourseware", "stanford online", "harvard online", "berkeley online", "data science", "computer science", "python", "bootcamp", "certificate", "verified", "professional", "subscription", "monthly", "annual", "access", "membership"],
        "Travel": ["delta", "american airlines", "united", "southwest", "jetblue", "alaska", "hawaiian", "spirit", "frontier", "allegiant", "sun country", "breeze", "air canada", "westjet", "british airways", "lufthansa", "air france", "klm", "emirates", "qatar airways", "singapore airlines", "cathay pacific", "ana", "japan airlines", "qantas", "air new zealand", "marriott", "hilton", "hyatt", "ihg", "wyndham", "choice", "best western", "radisson", "accor", "four seasons", "ritz-carlton", "st. regis", "w hotels", "edition", "luxury collection", "tribute portfolio", "design hotels", "airbnb", "vrbo", "booking.com", "expedia", "kayak", "skyscanner", "google flights", "hopper", "scott's cheap flights", "going", "secret flying", "the flight deal", "airfarewatchdog", "travelzoo", "groupon getaways", "living social", "priceline", "hotwire", "tripadvisor", "lonely planet", "rick steves", "fodor's", "frommer's", "rough guides", "bradt guides", "moon travel guides", "national geographic traveler", "conde nast traveler", "departures magazine", "afara magazine", "delta sky magazine", "american way", "united hemisphere", "southwest the magazine", "jetblue mint magazine", "alaska beyond", "hawaiian airlines hana hou", "flight", "hotel", "airline", "airfare", "booking", "reservation", "round trip", "one way", "business class", "first class", "economy", "premium economy", "luggage", "carry on", "checked bag", "airport", "layover", "connection", "direct", "nonstop", "roundtrip", "vacation", "all inclusive", "resort", "cruise", "package"],
        "Personal Care": ["supercuts", "great clips", "sport clips", "fantastic sams", "hair cuttery", "drybar", "blowbar", "ulta beauty", "sephora", "mac cosmetics", "bobbi brown", "laura mercier", "charlotte tilbury", "nars", "too faced", "urban decay", "anastasia beverly hills", "benefit cosmetics", "tarte", "fenty beauty", "rare beauty", "glossier", "drunk elephant", "the ordinary", "cera ve", "la roche posay", "neutrogena", "olay", "l'oreal", "roc", "aveeno", "eucerin", "cetaphil", "vanicream", "aquaphor", "vaseline", "nivea", "pond's", "bioderma", "garnier", "simple", "planet fitness", "la fitness", "24 hour fitness", "equinox", "soulcycle", "flywheel", "orange theory", "f45", "barre3", "pure barre", "the barre code", "yogaworks", "corepower yoga", "modo yoga", "yoga six", "club pilates", "solidcore", "pilates proworks", "massage envy", "hand and stone", "elements massage", "massage heights", "spa week", "spa finder", "mindbody", "classpass", "gympass", "peerfit", "fiton", "nike training club", "apple fitness plus", "peloton", "beachbody", "daily burn", "obé", "alo moves", "glo", "yoga international", "ekhart yoga", "do yoga with me", "yoga with adriene", "boho beautiful", "saturno movement", "movement for modern life", "the yoga collective", "haircut", "color", "highlights", "blowout", "makeup", "skincare", "facial", "massage", "gym", "fitness", "yoga", "pilates", "cycling", "spin", "hiit", "barre", "reformer", "trainer", "membership", "wellness", "meditation", "sunscreen", "moisturizer", "cleanser", "serum", "retinol", "vitamin c", "hyaluronic acid", "eczema", "cerave", "cetaphil", "vanicream", "aquaphor", "nivea", "micellar water", "makeup remover", "wipes"],
        "Other": ["post office", "ups", "fedex", "dhl", "usps", "stamps.com", "shippo", "shipstation", "ordoro", "shipping easy", "dry cleaning", "laundry", "laundromat", "tide cleaners", "zips cleaners", "martinizing", "cd one price cleaners", "coin laundry", "speed queen", "maytag", "whirlpool", "electrolux", "uni first", "cintas", "arament", "g&k services", "prudent overall supply", "city wide maintenance", "janipro", "janiking", "coverall", "vanguard cleaning", "stratus building solutions", "anago cleaning systems", "jani king", "service master clean", "servpro", "belfor", "paul davis restoration", "rainbow international", "puroclean", "911 restoration", "steamatic", "coit cleaning", "stanley steemer", "chem dry", "oxy fresh", "zerorez", "heaven's best", "citrus fresh", "green choice", "all green", "american carpet cleaning", "pet supply plus", "pet supermarket", "pet sense", "tractor supply co", "rural king", "orr's farm supply", "southern states cooperative", "agway", "blue seal feeds", "poulin grain", "nutrena feeds", "cargill animal nutrition", "purina animal nutrition", "land o'lakes", "dmo feeds", "kent nutrition group", "tribute equine nutrition", "progressive nutrition", "platinum performance", "smartpak", "valley vet supply", "jeffers", "stateline tack", "dover saddlery", "schneider saddlery", "mary's tack and feed", "state line tack", "horse.com", "equine", "horse", "tack", "saddle", "bridle", "riding", "apparel", "feed", "grain", "supplements", "wellness", "barn", "stable", "farrier", "veterinary", "vaccines", "deworming", "hoof care", "blanket", "sheet", "fly mask", "grooming", "shampoo", "conditioner", "detangler", "brush", "comb", "curry comb", "hoof pick", "sweat scraper"],
    }

    keywords = category_keywords.get(predicted_category, [])
    matches = [kw for kw in keywords if kw in text_lower]
    if not matches:
        return "No strong keyword match found in receipt text."
    unique_matches = list(dict.fromkeys(matches))[:5]
    return f"Matched keywords: {', '.join(unique_matches)}"


def _determine_final_category(
    primary_cat: str, primary_conf: float,
    backup_cat: str, backup_conf: float,
    text: str
) -> tuple[str, str, bool, str]:
    agreement = primary_cat == backup_cat
    both_confident = primary_conf >= 0.6 and backup_conf >= 0.6
    both_low = primary_conf < 0.4 and backup_conf < 0.4

    if agreement and both_confident:
        final = primary_cat
        status = "agree"
        explanation = _extract_explanation(text, final)
    elif agreement and not both_confident:
        final = primary_cat
        status = "agree_low_confidence"
        explanation = _extract_explanation(text, final) + " Low confidence - review recommended."
    elif not agreement and primary_conf > backup_conf + 0.15:
        final = primary_cat
        status = "primary_higher"
        explanation = f"Models differ. Primary (MLP): {primary_cat} ({primary_conf:.0%}), Backup (LR): {backup_cat} ({backup_conf:.0%}). " + _extract_explanation(text, final)
    elif not agreement and backup_conf > primary_conf + 0.15:
        final = backup_cat
        status = "backup_higher"
        explanation = f"Models differ. Backup (LR): {backup_cat} ({backup_conf:.0%}), Primary (MLP): {primary_cat} ({primary_conf:.0%}). " + _extract_explanation(text, final)
    elif both_low:
        final = "Other"
        status = "uncertain"
        explanation = "Both models show low confidence. Insufficient evidence for reliable classification."
    else:
        final = primary_cat
        status = "close"
        explanation = f"Models differ with similar confidence. Defaulting to Primary (MLP). " + _extract_explanation(text, final)

    needs_review = status in ("agree_low_confidence", "primary_higher", "backup_higher", "close", "uncertain")
    return final, status, needs_review, explanation


def classify_expense(
    text: str, corrections: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    correction_data = tuple(
        sorted(
            {
                (str(record.get("training_text") or ""), str(record.get("category") or ""))
                for record in (corrections or [])
                if record.get("training_text") and record.get("category") in CATEGORIES
            }
        )
    )
    primary, backup = _load_or_train_models(correction_data)
    safe_text = text.strip() or "unknown expense"
    primary_cat, primary_conf = _predict(primary, safe_text)
    backup_cat, backup_conf = _predict(backup, safe_text)

    final_category, agreement_status, needs_review, explanation = _determine_final_category(
        primary_cat, primary_conf, backup_cat, backup_conf, safe_text
    )

    return {
        "category": final_category,
        "recommended_category": final_category if not needs_review else "Uncertain",
        "confidence": primary_conf,
        "confidence_warning": primary_conf < 0.5 or needs_review,
        "neural_category": backup_cat,
        "neural_confidence": backup_conf,
        "neural_confidence_warning": backup_conf < 0.5 or needs_review,
        "agreement_status": agreement_status,
        "needs_review": needs_review,
        "requires_review": needs_review,
        "disagreement": primary_cat != backup_cat,
        "confidence_note": "Evidence scores are uncalibrated; review uncertain predictions and model disagreement.",
        "explanation": explanation,
        "logistic_category": backup_cat,
        "logistic_confidence": backup_conf,
        "primary_model_name": _ACTIVE_MODEL_NAME,
    }


def clear_model_cache() -> None:
    _load_or_train_models.cache_clear()


def save_user_correction(
    receipt_id: int,
    original_text: str,
    predicted_category: str,
    corrected_category: str,
    db_path: str | Path = None
) -> None:
    from .database import save_user_correction as persist_correction, DATABASE_PATH
    if db_path is None:
        db_path = DATABASE_PATH
    persist_correction(
        receipt_id, original_text, predicted_category, corrected_category, db_path
    )
