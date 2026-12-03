#!/usr/bin/env python3
"""
Merchant-aware dataset audit and grouping for V3.1 - Fixed matching
"""

import re
from collections import defaultdict
from receipt_analyzer.classifier import _REALISTIC_EXAMPLES, _SIMPLE_EXAMPLES, CATEGORIES

# Known merchant patterns - only exact merchant names, with word boundary matching
MERCHANT_PATTERNS = {
    # Groceries
    "whole foods market": [r"\bwhole foods market\b", r"\bwhole foods 365\b"],
    "safeway": [r"\bsafeway\b"],
    "trader joes": [r"\btrader joes\b", r"\btrader joe's\b"],
    "costco": [r"\bcostco\b", r"\bcostco gas station\b", r"\bcostco optical\b", r"\bcostco kirkland\b"],
    "aldi": [r"\baldi\b", r"\baldi simply nature\b"],
    "kroger": [r"\bkroger\b", r"\bkroger banner\b", r"\bkroger california\b", r"\bkroger colorado\b", r"\bkroger cincinnati\b", r"\bkroger missouri\b", r"\bkroger kansas\b", r"\bkroger utah\b", r"\bkroger arizona\b", r"\bkroger pacific northwest\b", r"\bkroger seattle\b", r"\bkroger mountain west\b", r"\bkroger midwest\b", r"\bkroger north carolina\b", r"\bkroger wisconsin\b", r"\bralphs kroger\b", r"\bfred meyer kroger\b", r"\bqfc kroger\b", r"\bking soopers kroger\b", r"\bcity market kroger\b", r"\bfry's kroger\b", r"\bsmith's kroger\b", r"\bdillons kroger\b", r"\bgerbes kroger\b", r"\bbaker's kroger\b", r"\bowens kroger\b", r"\bpay less kroger\b", r"\bjay c kroger\b", r"\bscott's kroger\b", r"\bfood co kroger\b", r"\bharris teeter kroger\b", r"\broundy's kroger\b"],
    "publix": [r"\bpublix\b"],
    "walmart grocery": [r"\bwalmart grocery\b", r"\bwalmart great value\b"],
    "heb": [r"\bheb\b"],
    "wegmans": [r"\bwegmans\b"],
    "target grocery": [r"\btarget grocery\b", r"\btarget threshold\b"],
    "meijer": [r"\bmeijer\b"],
    "hy vee": [r"\bhy vee\b"],
    "food lion": [r"\bfood lion\b"],
    "giant eagle": [r"\bgiant eagle\b", r"\bgetgo giant eagle\b"],
    "stop shop": [r"\bstop shop\b"],
    "ralphs": [r"\bralphs\b"],
    "vons": [r"\bvons\b"],
    "shoprite": [r"\bshoprite\b"],
    "harris teeter": [r"\bharris teeter\b"],
    "winco": [r"\bwinco\b"],
    "market basket": [r"\bmarket basket\b"],
    "piggly wiggly": [r"\bpiggly wiggly\b"],
    "ingles": [r"\bingles\b"],
    "fresh thyme": [r"\bfresh thyme\b"],
    "sprouts": [r"\bsprouts\b", r"\bsprouts farmers market\b"],
    "amazon fresh": [r"\bamazon fresh\b"],
    "save a lot": [r"\bsave a lot\b"],
    "food 4 less": [r"\bfood 4 less\b"],
    "lidl": [r"\blidl\b"],

    # Clothing & Apparel
    "macys": [r"\bmacys\b"],
    "nordstrom": [r"\bnordstrom\b"],
    "gap": [r"\bgap\b", r"\bgap kids\b", r"\bathleta gap\b"],
    "old navy": [r"\bold navy\b"],
    "j crew": [r"\bj crew\b", r"\bj crew factory\b"],
    "banana republic": [r"\bbanana republic\b"],
    "uniqlo": [r"\buniqlo\b"],
    "h&m": [r"\bh&m\b", r"\bh & m\b"],
    "zara": [r"\bzara\b"],
    "target clothing": [r"\btarget clothing\b", r"\btarget cat & jack\b"],
    "walmart george": [r"\bwalmart george\b"],
    "kohls": [r"\bkohls\b", r"\bkohls sonoma life\b"],
    "tj maxx": [r"\btj maxx\b", r"\btj maxx home goods\b"],
    "marshalls": [r"\bmarshalls\b"],
    "ross": [r"\bross\b", r"\bross dress for less\b"],
    "dsw": [r"\bdsw\b"],
    "famous footwear": [r"\bfamous footwear\b"],
    "foot locker": [r"\bfoot locker\b"],
    "finish line": [r"\bfinish line\b"],
    "journeys": [r"\bjourneys\b"],
    "urban outfitters": [r"\burban outfitters\b"],
    "american eagle": [r"\bamerican eagle\b", r"\bamerican eagle outfitters\b"],
    "aerie": [r"\baerie\b"],
    "victorias secret": [r"\bvictorias secret\b", r"\bvictoria's secret\b", r"\bpink\b"],
    "lululemon": [r"\blululemon\b", r"\blululemon athletica\b"],
    "athleta": [r"\bathleta\b"],
    "under armour": [r"\bunder armour\b"],
    "patagonia": [r"\bpatagonia\b"],
    "north face": [r"\bnorth face\b", r"\bthe north face\b"],
    "columbia": [r"\bcolumbia\b", r"\bcolumbia sportswear\b"],
    "rei": [r"\brei\b", r"\brei co-op\b"],
    "eddie bauer": [r"\beddie bauer\b"],
    "lands end": [r"\blands end\b", r"\blands' end\b"],
    "ll bean": [r"\bll bean\b", r"\bl\.l\. bean\b"],
    "carhartt": [r"\bcarhartt\b"],
    "dickies": [r"\bdickies\b"],
    "red wing": [r"\bred wing\b", r"\bred wing heritage\b"],
    "timberland": [r"\btimberland\b"],
    "dr martens": [r"\bdr martens\b", r"\bdoc martens\b"],
    "ugg": [r"\bugg\b", r"\bugg australia\b"],

    # Food & Dining
    "starbucks": [r"\bstarbucks\b"],
    "mcdonalds": [r"\bmcdonalds\b", r"\bmcdonald's\b"],
    "chipotle": [r"\bchipotle\b", r"\bchipotle mexican grill\b"],
    "subway": [r"\bsubway\b"],
    "panera": [r"\bpanera\b", r"\bpanera bread\b"],
    "dominos": [r"\bdominos\b", r"\bdomino's\b"],
    "pizza hut": [r"\bpizza hut\b"],
    "papa johns": [r"\bpapa johns\b", r"\bpapa john's\b"],
    "chick fil a": [r"\bchick fil a\b", r"\bchick-fil-a\b"],
    "popeyes": [r"\bpopeyes\b"],
    "kfc": [r"\bkfc\b"],
    "taco bell": [r"\btaco bell\b"],
    "wendys": [r"\bwendys\b", r"\bwendy's\b"],
    "burger king": [r"\bburger king\b"],
    "five guys": [r"\bfive guys\b"],
    "shake shack": [r"\bshake shack\b"],
    "in n out": [r"\bin n out\b", r"\bin-n-out\b"],
    "whataburger": [r"\bwhataburger\b"],
    "culvers": [r"\bculvers\b", r"\bculver's\b"],
    "freddys": [r"\bfreddys\b", r"\bfreddy's\b"],
    "panda express": [r"\bpanda express\b"],
    "qdoaba": [r"\bqdoaba\b"],
    "moe's": [r"\bmoe's\b", r"\bmoes southwest grill\b"],
    "cafe rio": [r"\bcafe rio\b"],
    "olive garden": [r"\bolive garden\b"],
    "red lobster": [r"\bred lobster\b"],
    "texas roadhouse": [r"\btexas roadhouse\b"],
    "outback": [r"\boutback\b", r"\boutback steakhouse\b"],
    "longhorn": [r"\blonghorn\b", r"\blonghorn steakhouse\b"],
    "applebees": [r"\bapplebees\b", r"\bapplebee's\b"],
    "chilis": [r"\bchilis\b", r"\bchili's\b"],
    "tgi fridays": [r"\btgi fridays\b", r"\bt\.g\.i\. fridays\b"],
    "buffalo wild wings": [r"\bbuffalo wild wings\b"],
    "hometown buffet": [r"\bhometown buffet\b"],
    "golden corral": [r"\bgolden corral\b"],
    "cracker barrel": [r"\bcracker barrel\b"],
    "dennys": [r"\bdennys\b", r"\bdenny's\b"],
    "ihop": [r"\bihop\b"],
    "waffle house": [r"\bwaffle house\b"],
    "first watch": [r"\bfirst watch\b"],
    "magnolia bakery": [r"\bmagnolia bakery\b"],
    "levain": [r"\blevain\b", r"\blevain bakery\b"],
    "insomnia cookies": [r"\binsomnia cookies\b"],
    "crumbly": [r"\bcrumble\b", r"\bcrumble cookies\b"],
    "original pancake house": [r"\boriginal pancake house\b"],

    # Electronics
    "best buy": [r"\bbest buy\b"],
    "apple store": [r"\bapple store\b"],
    "micro center": [r"\bmicro center\b"],
    "newegg": [r"\bnewegg\b"],
    "b&h": [r"\bb&h\b", r"\bb&h photo\b"],
    "sony store": [r"\bsony store\b"],
    "microsoft store": [r"\bmicrosoft store\b"],
    "samsung": [r"\bsamsung\b", r"\bsamsung galaxy\b", r"\bsamsung odyssey\b", r"\bsamsung t9\b"],
    "google store": [r"\bgoogle store\b"],
    "dell": [r"\bdell\b", r"\bdell xps\b", r"\bdell ultrasharp\b"],
    "lenovo": [r"\blenovo\b", r"\blenovo thinkpad\b", r"\blenovo legion\b"],
    "hp": [r"\bhp\b", r"\bhp spectre\b"],
    "asus": [r"\basus\b", r"\basus rog\b"],
    "msi": [r"\bmsi\b"],
    "razer": [r"\brazer\b"],
    "lg": [r"\blg\b", r"\blg ultragear\b"],
    "logitech": [r"\blogitech\b"],
    "keychron": [r"\bkeychron\b"],
    "steelseries": [r"\bsteelseries\b"],
    "bose": [r"\bbose\b"],
    "jabra": [r"\bjabra\b"],
    "anker": [r"\banker\b"],
    "belkin": [r"\bbelkin\b"],
    "caldigit": [r"\bcaldigit\b"],
    "owc": [r"\bowc\b"],
    "wd": [r"\bwd\b", r"\bwd black\b"],
    "seagate": [r"\bseagate\b"],
    "synology": [r"\bsynology\b"],
    "eero": [r"\beero\b"],
    "ubiquiti": [r"\bubiquiti\b"],
    "roku": [r"\broku\b"],
    "apple tv": [r"\bapple tv\b"],
    "nvidia": [r"\bnvidia\b", r"\bnvidia shield\b", r"\brtx\b"],
    "meta": [r"\bmeta\b", r"\bmeta quest\b"],
    "valve": [r"\bvalve\b", r"\bvalve index\b", r"\bsteam deck\b"],
    "asus rog ally": [r"\basus rog ally\b", r"\brog ally\b"],
    "lenovo legion go": [r"\blenovo legion go\b", r"\blegion go\b"],

    # Healthcare & Pharmacy
    "cvs": [r"\bcvs\b", r"\bcvs pharmacy\b", r"\bcvs health\b", r"\bcvs minute clinic\b", r"\bcvs optical\b"],
    "walgreens": [r"\bwalgreens\b", r"\bwalgreens photo\b"],
    "rite aid": [r"\bprite aid\b"],
    "express scripts": [r"\bexpress scripts\b"],
    "kaiser": [r"\bkaiser\b", r"\bkaiser permanente\b"],
    "warby parker": [r"\bwarby parker\b"],
    "zenni": [r"\bzenni\b", r"\bzenni optical\b"],
    "costco optical": [r"\bcostco optical\b"],
    "walmart vision": [r"\bwalmart vision\b", r"\bwalmart vision center\b"],
    "target optical": [r"\btarget optical\b"],
    "gnc": [r"\bgnc\b"],
    "vitamin shoppe": [r"\bvitamin shoppe\b"],
    "pharmaca": [r"\bpharmaca\b"],
    "apteka": [r"\bapteka\b"],
    "express care": [r"\bexpress care\b"],
    "concentra": [r"\bconcentra\b"],
    "patient first": [r"\bpatient first\b"],
    "medexpress": [r"\bmedexpress\b"],
    "nextcare": [r"\bnextcare\b"],
    "fastmed": [r"\bfastmed\b"],
    "care spot": [r"\bcare spot\b"],
    "hca": [r"\bhca\b", r"\bhca healthcare\b"],
    "tenet": [r"\btenet\b", r"\btenet healthcare\b"],
    "universal health": [r"\buniversal health\b", r"\buniversal health services\b"],
    "ascension": [r"\bascension\b", r"\bascension health\b"],
    "providence": [r"\bprovidence\b", r"\bprovidence health\b"],
    "dignity": [r"\bdignity\b", r"\bdignity health\b"],
    "common spirit": [r"\bcommon spirit\b", r"\bcommon spirit health\b"],
    "trinity": [r"\btrinity\b", r"\btrinity health\b"],
    "catholic health": [r"\bcatholic health\b"],
    "baylor": [r"\bbaylor\b", r"\bbaylor scott white\b"],
    "memorial": [r"\bmemorial\b", r"\bmemorial hermann\b"],

    # Transportation
    "uber": [r"\buber\b", r"\buber ride\b", r"\buber black\b", r"\buber eats\b", r"\buber freight\b"],
    "lyft": [r"\blyft\b", r"\blyft xl\b", r"\blyft shared\b"],
    "yellow cab": [r"\byellow cab\b", r"\bnyc taxi\b", r"\bchicago taxi\b", r"\bla taxi\b", r"\bdc taxi\b"],
    "mbta": [r"\bmbta\b"],
    "nyc metrocard": [r"\bnyc metrocard\b", r"\bmetrocard\b"],
    "chicago cta": [r"\bchicago cta\b", r"\bcta\b", r"\bventra\b"],
    "dc metro": [r"\bdc metro\b", r"\bsmartrip\b"],
    "sf muni": [r"\bsf muni\b", r"\bmuni\b", r"\bclipper\b"],
    "bart": [r"\bbart\b"],
    "seattle orca": [r"\bseattle orca\b", r"\borca\b"],
    "portland trimet": [r"\bportland trimet\b", r"\btrimet\b", r"\bhop fastpass\b"],
    "denver rtd": [r"\bdenver rtd\b", r"\brtd\b"],
    "minneapolis metro": [r"\bminneapolis metro\b", r"\bmetro transit\b", r"\bgo-to card\b"],
    "amtrak": [r"\bamtrak\b", r"\bamtrak northeast regional\b", r"\bamtrak acela\b", r"\bamtrak california zephyr\b"],
    "greyhound": [r"\bgreyhound\b"],
    "megabus": [r"\bmegabus\b"],
    "flixtrain": [r"\bflixtrain\b"],
    "eurail": [r"\beurail\b"],
    "japan rail": [r"\bjapan rail\b", r"\bjapan rail pass\b"],
    "london underground": [r"\blondon underground\b", r"\boyster\b"],
    "paris metro": [r"\bparis metro\b", r"\bnavigo\b"],
    "tokyo metro": [r"\btokyo metro\b", r"\bpasmo\b", r"\bsuica\b"],
    "convoy": [r"\bconvoy\b"],
    "jb hunt": [r"\bjb hunt\b"],
    "schneider national": [r"\bschneider national\b", r"\bschneider\b"],
    "swift": [r"\bswift\b", r"\bswift transportation\b"],
    "werner": [r"\bwerner\b", r"\bwerner enterprises\b"],
    "knight swift": [r"\bknight swift\b", r"\bknight swift logistics\b"],

    # Fuel
    "shell": [r"\bshell\b", r"\bshell v-power\b"],
    "bp": [r"\bbp\b", r"\bbp ultimate\b"],
    "exxon": [r"\bexxon\b", r"\bexxon mobil\b", r"\bmobil 1 synthetic oil\b"],
    "chevron": [r"\bchevron\b", r"\bchevron with techron\b"],
    "speedway": [r"\bspeedway\b", r"\bspeedway ohio\b", r"\bspeedee rewards\b"],
    "circle k": [r"\bcircle k\b"],
    "7-eleven": [r"\b7-eleven\b", r"\b7 eleven\b"],
    "wawa": [r"\bwawa\b"],
    "sheetz": [r"\bsheetz\b"],
    "quiktrip": [r"\bquiktrip\b"],
    "costco gas": [r"\bcostco gas\b", r"\bcostco gas station\b", r"\bcostco kirkland signature\b"],
    "sam's club": [r"\bsam's club\b", r"\bsams club\b", r"\bmember's mark\b"],
    "bj's": [r"\bbj's\b", r"\bbjs wholesale\b", r"\bberkley jensen\b"],
    "pilot": [r"\bpilot\b", r"\bpilot travel center\b"],
    "flying j": [r"\bflying j\b"],
    "love's": [r"\blove's\b", r"\bloves travel stop\b"],
    "ta petro": [r"\bta petro\b"],
    "kwik trip": [r"\bkwik trip\b", r"\bkwik star\b"],
    "casey's": [r"\bcasey's\b", r"\bcaseys general store\b"],
    "kum & go": [r"\bkum & go\b", r"\bkum and go\b"],
    "maverik": [r"\bmaverik\b"],
    "holiday": [r"\bholiday\b", r"\bholiday stationstores\b"],
    "raceway": [r"\braceway\b"],
    "race trac": [r"\brace trac\b"],
    "thorntons": [r"\bthorntons\b"],
    "getgo": [r"\bgetgo\b"],
    "marathon": [r"\bmarathon\b", r"\bmarathon oil\b"],
    "sunoco": [r"\bsunoco\b"],
    "citgo": [r"\bcitgo\b"],
    "valero": [r"\bvalero\b"],
    "phillips 66": [r"\bphillips 66\b"],
    "conoco": [r"\bconoco\b"],
    "76": [r"\b76\b"],
    "arco": [r"\barco\b", r"\barco ampm\b"],
    "amps": [r"\bamps\b"],
    "chargepoint": [r"\bchargepoint\b", r"\bchargepoint home flex\b"],
    "evgo": [r"\bevgo\b"],
    "tesla supercharger": [r"\btesla supercharger\b", r"\btesla\b"],
    "electrify america": [r"\belectrify america\b"],
    "blink": [r"\bblink\b", r"\bblink charging\b"],
    "volta": [r"\bvolta\b"],

    # Entertainment
    "amc": [r"\bamc\b", r"\bamc theaters\b"],
    "regal": [r"\bregal\b", r"\bregal cinemas\b"],
    "cinemark": [r"\bcinemark\b"],
    "alamo": [r"\balamo\b", r"\balamo drafthouse\b"],
    "netflix": [r"\bnetflix\b"],
    "disney plus": [r"\bdisney plus\b", r"\bdisney\+\b"],
    "hulu": [r"\bhulu\b"],
    "hbo max": [r"\bhbo max\b", r"\bhbo\b"],
    "apple tv plus": [r"\bapple tv plus\b", r"\bapple tv\+\b"],
    "paramount plus": [r"\bparamount plus\b", r"\bparamount\+\b"],
    "peacock": [r"\bpeacock\b"],
    "spotify": [r"\bspotify\b"],
    "apple music": [r"\bapple music\b"],
    "amazon music": [r"\bamazon music\b"],
    "youtube premium": [r"\byoutube premium\b", r"\byoutube\b"],
    "sirius xm": [r"\bsirius xm\b", r"\bsiriusxm\b"],
    "audible": [r"\baudible\b"],
    "kindle": [r"\bkindle\b", r"\bkindle unlimited\b"],
    "nintendo": [r"\bnintendo\b", r"\bnintendo switch\b"],
    "playstation": [r"\bplaystation\b", r"\bplaystation 5\b", r"\bplaystation vr2\b"],
    "xbox": [r"\bxbox\b", r"\bxbox series x\b", r"\bxbox game pass\b"],
    "steam deck": [r"\bsteam deck\b", r"\bsteam\b"],
    "meta quest": [r"\bmeta quest\b", r"\bmeta quest 2\b", r"\bmeta quest 3\b"],
    "dave and busters": [r"\bdave and busters\b", r"\bdave & busters\b"],
    "main event": [r"\bmain event\b"],
    "bowlero": [r"\bbowlero\b", r"\bamf bowling\b"],
    "topgolf": [r"\btopgolf\b"],
    "puttshack": [r"\bputtshack\b"],
    "escape room": [r"\bescape room\b"],
    "ax throwing": [r"\bax throwing\b", r"\burban axes\b"],
    "pinball museum": [r"\bpinball museum\b"],
    "barcade": [r"\bbarcade\b"],
    "emerson theater": [r"\bemerson theater\b"],
    "red rocks": [r"\bred rocks\b", r"\bred rocks amphitheatre\b"],
    "hollywood bowl": [r"\bhollywood bowl\b"],
    "madison square garden": [r"\bmadison square garden\b", r"\bmsg\b"],
    "staples center": [r"\bstaples center\b", r"\bcrypto\.com arena\b"],
    "td garden": [r"\btd garden\b"],
    "united center": [r"\bunited center\b"],
    "american airlines center": [r"\bamerican airlines center\b"],
    "chase center": [r"\bchase center\b"],
    "ball arena": [r"\bball arena\b"],
    "footprint center": [r"\bfootprint center\b"],
    "moda center": [r"\bmoda center\b"],
    "climate pledge arena": [r"\bclimate pledge arena\b"],
    "t-mobile arena": [r"\bt-mobile arena\b"],
    "msg sphere": [r"\bmsg sphere\b", r"\bsphere\b"],

    # Shopping & Lifestyle
    "ikea": [r"\bikea\b"],
    "wayfair": [r"\bwayfair\b"],
    "crate and barrel": [r"\bcrate and barrel\b"],
    "williams sonoma": [r"\bwilliams sonoma\b"],
    "west elm": [r"\bwest elm\b"],
    "pottery barn": [r"\bpottery barn\b"],
    "home goods": [r"\bhome goods\b"],
    "bed bath beyond": [r"\bbed bath beyond\b", r"\bbed bath & beyond\b"],
    "buy buy baby": [r"\bbuy buy baby\b"],
    "container store": [r"\bcontainer store\b"],
    "michaels": [r"\bmichaels\b"],
    "joann": [r"\bjoann\b", r"\bjoann fabrics\b"],
    "hobby lobby": [r"\bhobby lobby\b"],
    "petco": [r"\bpetco\b"],
    "petsmart": [r"\bpetsmart\b"],
    "chewy": [r"\bchewy\b"],
    "barkbox": [r"\bbarkbox\b"],
    "vca": [r"\bvca\b", r"\bvca animal hospital\b"],
    "banfield": [r"\bbanfield\b", r"\bbanfield pet hospital\b"],
    "target threshold": [r"\btarget threshold\b"],
    "walmart mainstays": [r"\bwalmart mainstays\b"],
    "costco kirkland": [r"\bcostco kirkland\b", r"\bkirkland signature\b"],
    "sam's club": [r"\bsam's club\b", r"\bsams club\b"],
    "bj's wholesale": [r"\bbj's wholesale\b", r"\bbj's\b"],
    "amazon basics": [r"\bamazon basics\b"],
    "amazon essentials": [r"\bamazon essentials\b"],
    "whole foods 365": [r"\bwhole foods 365\b", r"\b365 brand\b"],
    "trader joe's": [r"\btrader joe's\b", r"\btrader joes\b"],
    "aldi": [r"\baldi\b", r"\baldi simply nature\b"],
    "lidl": [r"\blidl\b"],
    "ralphs": [r"\bralphs\b", r"\bralphs kroger\b"],
    "fred meyer": [r"\bfred meyer\b", r"\bfred meyer kroger\b"],
    "qfc": [r"\bqfc\b", r"\bqfc kroger\b"],
    "king soopers": [r"\bking soopers\b", r"\bking soopers kroger\b"],
    "city market": [r"\bcity market\b", r"\bcity market kroger\b"],
    "fry's": [r"\bfry's\b", r"\bfrys kroger\b"],
    "smith's": [r"\bsmith's\b", r"\bsmiths kroger\b"],
    "dillons": [r"\bdillons\b", r"\bdillons kroger\b"],
    "gerbes": [r"\bgerbes\b", r"\bgerbes kroger\b"],
    "baker's": [r"\bbaker's\b", r"\bbakers kroger\b"],
    "owens": [r"\bowens\b", r"\bowens kroger\b"],
    "pay less": [r"\bpay less\b", r"\bpay less kroger\b"],
    "jay c": [r"\bjay c\b", r"\bjay c kroger\b"],
    "scott's": [r"\bscott's\b", r"\bscotts kroger\b"],
    "food co": [r"\bfood co\b", r"\bfood co kroger\b"],
    "harris teeter": [r"\bharris teeter\b", r"\bharris teeter kroger\b"],
    "roundy's": [r"\broundy's\b", r"\broundys kroger\b"],

    # Utilities & Bills
    "con edison": [r"\bcon edison\b"],
    "national grid": [r"\bnational grid\b"],
    "eversource": [r"\beversource\b"],
    "pseg": [r"\bpseg\b"],
    "pge": [r"\bpge\b", r"\bpacific gas electric\b"],
    "sce": [r"\bsce\b", r"\bsouthern california edison\b"],
    "sdge": [r"\bsdge\b", r"\bsan diego gas electric\b"],
    "xcel energy": [r"\bxcel energy\b"],
    "duke energy": [r"\bduke energy\b"],
    "dominion energy": [r"\bdominion energy\b"],
    "southern company": [r"\bsouthern company\b"],
    "nextera energy": [r"\bnextera energy\b"],
    "verizon fios": [r"\bverizon fios\b", r"\bverizon 5g home\b", r"\bverizon wireless\b", r"\bverizon network\b"],
    "at&t": [r"\bat&t\b", r"\bat&t fiber\b", r"\bat&t wireless\b", r"\bat&t network\b"],
    "comcast": [r"\bcomcast\b", r"\bxfinity\b", r"\bcomcast xfinity\b", r"\bxfinity mobile\b"],
    "charter spectrum": [r"\bcharter spectrum\b", r"\bspectrum\b", r"\bspectrum mobile\b"],
    "cox communications": [r"\bcox communications\b", r"\bcox\b"],
    "frontier": [r"\bfrontier\b", r"\bfrontier fiber\b"],
    "centurylink": [r"\bcenturylink\b", r"\bquantum fiber\b"],
    "windstream": [r"\bwindstream\b", r"\bkinetic\b"],
    "t-mobile home internet": [r"\bt-mobile home internet\b", r"\bt-mobile\b", r"\bmetro by t-mobile\b"],
    "mint mobile": [r"\bmint mobile\b"],
    "visible": [r"\bvisible\b"],
    "google fi": [r"\bgoogle fi\b"],
    "consumer cellular": [r"\bconsumer cellular\b"],
    "cricket wireless": [r"\bcricket wireless\b"],
    "boost mobile": [r"\bboost mobile\b"],
    "waste management": [r"\bwaste management\b", r"\bwm waste management\b"],
    "republic services": [r"\brepublic services\b"],
    "city of chicago": [r"\bcity of chicago\b"],
    "nyc dep": [r"\bnyc dep\b"],
    "la dwp": [r"\bla dwp\b"],
    "houston public works": [r"\bhouston public works\b"],
    "phoenix water": [r"\bphoenix water\b"],
    "philadelphia water": [r"\bphiladelphia water\b"],
    "san diego public utilities": [r"\bsan diego public utilities\b"],
    "dallas water": [r"\bdallas water\b"],
    "austin energy": [r"\baustin energy\b"],
    "fort worth water": [r"\bfort worth water\b"],
    "san antonio water": [r"\bsan antonio water\b"],

    # Education
    "uc berkeley": [r"\buc berkeley\b", r"\buniversity of california berkeley\b", r"\bberkeley online\b"],
    "stanford": [r"\bstanford\b", r"\bstanford university\b", r"\bstanford online\b"],
    "mit": [r"\bmit\b", r"\bmassachusetts institute technology\b", r"\bmit opencourseware\b"],
    "harvard": [r"\bharvard\b", r"\bharvard college\b", r"\bharvard online\b", r"\bharvard cs50\b"],
    "yale": [r"\byale\b", r"\byale university\b"],
    "princeton": [r"\bprinceton\b", r"\bprinceton university\b"],
    "columbia": [r"\bcolumbia\b", r"\bcolumbia university\b"],
    "upenn": [r"\buniversity of pennsylvania\b", r"\bupenn\b"],
    "brown": [r"\bbrown\b", r"\bbrown university\b"],
    "dartmouth": [r"\bdartmouth\b", r"\bdartmouth college\b"],
    "cornell": [r"\bcornell\b", r"\bcornell university\b"],
    "uchicago": [r"\buniversity of chicago\b", r"\buchicago\b"],
    "northwestern": [r"\bnorthwestern\b", r"\bnorthwestern university\b"],
    "duke": [r"\bduke\b", r"\bduke university\b"],
    "vanderbilt": [r"\bvanderbilt\b", r"\bvanderbilt university\b"],
    "rice": [r"\brice\b", r"\brice university\b"],
    "washu": [r"\bwashington university\b", r"\bwashu\b"],
    "emory": [r"\bemory\b", r"\bemory university\b"],
    "georgetown": [r"\bgeorgetown\b", r"\bgeorgetown university\b"],
    "notre dame": [r"\bnotre dame\b", r"\buniversity of notre dame\b"],
    "cmu": [r"\bcarnegie mellon\b", r"\bcarnegie mellon university\b", r"\bcmu\b"],
    "nyu": [r"\bnyu\b", r"\bnew york university\b"],
    "umich": [r"\buniversity of michigan\b", r"\bumich\b"],
    "ucla": [r"\bucla\b", r"\buniversity of california los angeles\b"],
    "uc san diego": [r"\buc san diego\b", r"\bucsd\b"],
    "uc santa barbara": [r"\buc santa barbara\b", r"\bucsb\b"],
    "uc irvine": [r"\buc irvine\b", r"\buci\b"],
    "uc davis": [r"\buc davis\b", r"\bucd\b"],
    "uc santa cruz": [r"\buc santa cruz\b", r"\bucsc\b"],
    "uc riverside": [r"\buc riverside\b", r"\bucr\b"],
    "uc merced": [r"\buc merced\b", r"\bucm\b"],
    "community college": [r"\bcommunity college\b", r"\bcity college\b", r"\bsanta monica college\b", r"\bpasadena city college\b", r"\bde anza\b", r"\bfoothill\b", r"\bdiablo valley\b", r"\borange coast\b", r"\bsaddleback\b", r"\birvine valley\b", r"\bfullerton\b", r"\bcypress\b", r"\bgolden west\b", r"\bcoastline\b", r"\bsantiago canyon\b"],
    "coursera": [r"\bcoursera\b"],
    "edx": [r"\bedx\b"],
    "udemy": [r"\budemy\b"],
    "pluralsight": [r"\bpluralsight\b"],
    "linkedin learning": [r"\blinkedin learning\b"],
    "skillshare": [r"\bskillshare\b"],
    "masterclass": [r"\bmasterclass\b"],
    "brilliant": [r"\bbrilliant\b"],
    "datacamp": [r"\bdatacamp\b"],
    "codecademy": [r"\bcodecademy\b"],
    "freecodecamp": [r"\bfreecodecamp\b"],
    "khan academy": [r"\bkhan academy\b"],

    # Travel
    "delta": [r"\bdelta\b", r"\bdelta air lines\b", r"\bdelta sky magazine\b"],
    "american airlines": [r"\bamerican airlines\b", r"\bamerican way\b", r"\badvantage\b"],
    "united": [r"\bunited\b", r"\bunited airlines\b", r"\bunited hemisphere\b", r"\bmileageplus\b"],
    "southwest": [r"\bsouthwest\b", r"\bsouthwest airlines\b", r"\bsouthwest the magazine\b", r"\brapid rewards\b"],
    "jetblue": [r"\bjetblue\b", r"\bjetblue mint magazine\b", r"\btrueblue\b"],
    "alaska": [r"\balaska\b", r"\balaska airlines\b", r"\balaska beyond\b", r"\bmileage plan\b"],
    "hawaiian": [r"\bhawaiian\b", r"\bhawaiian airlines\b", r"\bhana hou\b", r"\bhawaiianmiles\b"],
    "spirit": [r"\bspirit\b", r"\bspirit airlines\b"],
    "frontier": [r"\bfrontier\b", r"\bfrontier airlines\b"],
    "allegiant": [r"\ballegiant\b", r"\ballegiant air\b"],
    "sun country": [r"\bsun country\b", r"\bsun country airlines\b"],
    "breeze": [r"\bbreeze\b", r"\bbreeze airways\b"],
    "air canada": [r"\bair canada\b"],
    "westjet": [r"\bwestjet\b"],
    "british airways": [r"\bbritish airways\b"],
    "lufthansa": [r"\blufthansa\b"],
    "air france": [r"\bair france\b"],
    "klm": [r"\bklm\b"],
    "emirates": [r"\bemirates\b"],
    "qatar airways": [r"\bqatar airways\b"],
    "singapore airlines": [r"\bsingapore airlines\b"],
    "cathay pacific": [r"\bcathay pacific\b"],
    "ana": [r"\bana\b", r"\ball nippon airways\b"],
    "japan airlines": [r"\bjapan airlines\b", r"\bjal\b"],
    "qantas": [r"\bqantas\b"],
    "air new zealand": [r"\bair new zealand\b"],
    "marriott": [r"\bmarriott\b", r"\bmarriott bonvoy\b", r"\bmarriott rewards\b", r"\britz-carlton\b", r"\bst\. regis\b", r"\bw hotels\b", r"\bedition\b", r"\bluxury collection\b", r"\btribute portfolio\b", r"\bdesign hotels\b"],
    "hilton": [r"\bhilton\b", r"\bhilton honors\b", r"\baspire\b"],
    "hyatt": [r"\bhyatt\b", r"\bworld of hyatt\b"],
    "ihg": [r"\bihg\b", r"\bintercontinental\b", r"\bihg one rewards\b"],
    "wyndham": [r"\bwyndham\b", r"\bwyndham rewards\b"],
    "choice": [r"\bchoice\b", r"\bchoice privileges\b"],
    "best western": [r"\bbest western\b", r"\bbest western rewards\b"],
    "radisson": [r"\bradisson\b", r"\bradisson rewards\b"],
    "accor": [r"\baccor\b", r"\baccor live limitless\b"],
    "four seasons": [r"\bfour seasons\b"],
    "airbnb": [r"\bairbnb\b"],
    "vrbo": [r"\bvrbo\b"],
    "booking.com": [r"\bbooking\.com\b", r"\bbooking\.com genius\b"],
    "expedia": [r"\bexpedia\b", r"\bexpedia rewards\b"],
    "kayak": [r"\bkayak\b"],
    "skyscanner": [r"\bskyscanner\b"],
    "google flights": [r"\bgoogle flights\b"],
    "hopper": [r"\bhopper\b"],
    "scott's cheap flights": [r"\bscott's cheap flights\b", r"\bgoing\b"],
    "secret flying": [r"\bsecret flying\b"],
    "the flight deal": [r"\bthe flight deal\b"],
    "airfarewatchdog": [r"\bairfarewatchdog\b"],
    "travelzoo": [r"\btravelzoo\b"],
    "groupon": [r"\bgroupon\b", r"\bgroupon getaways\b"],
    "living social": [r"\bliving social\b", r"\bliving social escapes\b"],
    "priceline": [r"\bpriceline\b"],
    "hotwire": [r"\bhotwire\b"],
    "tripadvisor": [r"\btripadvisor\b"],
    "lonely planet": [r"\blonely planet\b"],
    "rick steves": [r"\brick steves\b"],
    "fodor's": [r"\bfodor's\b", r"\bfodors\b"],
    "frommer's": [r"\bfrommer's\b", r"\bfrommers\b"],
    "rough guides": [r"\brough guides\b"],
    "bradt guides": [r"\bbradt guides\b"],
    "moon travel": [r"\bmoon travel\b", r"\bmoon travel guides\b"],
    "national geographic traveler": [r"\bnational geographic traveler\b"],
    "conde nast traveler": [r"\bconde nast traveler\b"],
    "departures magazine": [r"\bdepartures magazine\b"],
    "afara magazine": [r"\bafara magazine\b"],

    # Personal Care
    "supercuts": [r"\bsupercuts\b"],
    "great clips": [r"\bgreat clips\b"],
    "sport clips": [r"\bsport clips\b"],
    "fantastic sams": [r"\bfantastic sams\b"],
    "hair cuttery": [r"\bhair cuttery\b"],
    "drybar": [r"\bdrybar\b"],
    "blowbar": [r"\bblowbar\b"],
    "ulta": [r"\bulta\b", r"\bulta beauty\b"],
    "sephora": [r"\bsephora\b"],
    "mac cosmetics": [r"\bmac cosmetics\b", r"\bmac\b"],
    "bobbi brown": [r"\bbobbi brown\b"],
    "laura mercier": [r"\blaura mercier\b"],
    "charlotte tilbury": [r"\bcharlotte tilbury\b"],
    "nars": [r"\bnars\b"],
    "too faced": [r"\btoo faced\b"],
    "urban decay": [r"\burban decay\b"],
    "anastasia beverly hills": [r"\banastasia beverly hills\b", r"\banastasia\b"],
    "benefit cosmetics": [r"\bbenefit cosmetics\b", r"\bbenefit\b"],
    "tarte": [r"\btarte\b"],
    "fenty beauty": [r"\bfenty beauty\b", r"\bfenty\b"],
    "rare beauty": [r"\brare beauty\b"],
    "glossier": [r"\bglossier\b"],
    "drunk elephant": [r"\bdrunk elephant\b"],
    "the ordinary": [r"\bthe ordinary\b"],
    "cera ve": [r"\bcera ve\b", r"\bcerave\b"],
    "la roche posay": [r"\bla roche posay\b", r"\bla roche-posay\b"],
    "neutrogena": [r"\bneutrogena\b"],
    "olay": [r"\bolay\b"],
    "l'oreal": [r"\bl'oreal\b", r"\bloreal\b"],
    "roc": [r"\broc\b"],
    "aveeno": [r"\baveeno\b"],
    "eucerin": [r"\beucerin\b"],
    "cetaphil": [r"\bcetaphil\b"],
    "vanicream": [r"\bvanicream\b"],
    "aquaphor": [r"\baquaphor\b"],
    "vaseline": [r"\bvaseline\b"],
    "nivea": [r"\bnivea\b"],
    "pond's": [r"\bpond's\b", r"\bponds\b"],
    "bioderma": [r"\bbioderma\b"],
    "garnier": [r"\bgarnier\b"],
    "simple": [r"\bsimple\b", r"\bsimple kind to skin\b"],
    "planet fitness": [r"\bplanet fitness\b"],
    "la fitness": [r"\bla fitness\b"],
    "24 hour fitness": [r"\b24 hour fitness\b"],
    "equinox": [r"\bequinox\b"],
    "soulcycle": [r"\bsoulcycle\b"],
    "flywheel": [r"\bflywheel\b", r"\bflywheel sports\b"],
    "orange theory": [r"\borange theory\b", r"\borangetheory\b"],
    "f45": [r"\bf45\b", r"\bf45 training\b"],
    "barre3": [r"\bbarre3\b"],
    "pure barre": [r"\bpure barre\b"],
    "the barre code": [r"\bthe barre code\b"],
    "yogaworks": [r"\byogaworks\b"],
    "corepower yoga": [r"\bcorepower yoga\b"],
    "modo yoga": [r"\bmodo yoga\b"],
    "yoga six": [r"\byoga six\b"],
    "club pilates": [r"\bclub pilates\b"],
    "solidcore": [r"\bsolidcore\b"],
    "pilates proworks": [r"\bpilates proworks\b"],
    "massage envy": [r"\bmassage envy\b"],
    "hand and stone": [r"\bhand and stone\b"],
    "elements massage": [r"\belements massage\b"],
    "massage heights": [r"\bmassage heights\b"],
    "spa week": [r"\bspa week\b"],
    "spa finder": [r"\bspa finder\b"],
    "mindbody": [r"\bmindbody\b"],
    "classpass": [r"\bclasspass\b"],
    "gympass": [r"\bgympass\b"],
    "peerfit": [r"\bpeerfit\b"],
    "fiton": [r"\bfiton\b"],
    "nike training club": [r"\bnike training club\b"],
    "apple fitness plus": [r"\bapple fitness plus\b", r"\bapple fitness\+\b"],
    "peloton": [r"\bpeloton\b"],
    "beachbody": [r"\bbeachbody\b", r"\bbeachbody on demand\b"],
    "daily burn": [r"\bdaily burn\b"],
    "obé": [r"\bobé\b", r"\bobe fitness\b"],
    "alo moves": [r"\balo moves\b"],
    "glo": [r"\bglo\b"],
    "yoga international": [r"\byoga international\b"],
    "ekhart yoga": [r"\bekhart yoga\b"],
    "do yoga with me": [r"\bdo yoga with me\b"],
    "yoga with adriene": [r"\byoga with adriene\b", r"\badriene\b"],
    "boho beautiful": [r"\bboho beautiful\b"],
    "saturno movement": [r"\bsaturno movement\b"],
    "movement for modern life": [r"\bmovement for modern life\b"],
    "the yoga collective": [r"\bthe yoga collective\b"],

    # Other
    "post office": [r"\bpost office\b", r"\busps\b", r"\bunited states postal service\b"],
    "ups": [r"\bups\b"],
    "fedex": [r"\bfedex\b", r"\bfedex express\b"],
    "dhl": [r"\bdhl\b"],
    "stamps.com": [r"\bstamps\.com\b"],
    "shippo": [r"\bshippo\b"],
    "shipstation": [r"\bshipstation\b"],
    "ordoro": [r"\bordoro\b"],
    "shipping easy": [r"\bshipping easy\b"],
    "dry cleaning": [r"\bdry cleaning\b", r"\btide cleaners\b", r"\bzips cleaners\b", r"\bmartinizing\b", r"\bcd one price cleaners\b"],
    "laundromat": [r"\blaundromat\b", r"\bcoin laundry\b"],
    "speed queen": [r"\bspeed queen\b"],
    "maytag": [r"\bmaytag\b"],
    "whirlpool": [r"\bwhirlpool\b"],
    "electrolux": [r"\belectrolux\b"],
    "uni first": [r"\buni first\b", r"\bunifirst\b"],
    "cintas": [r"\bcintas\b"],
    "arament": [r"\barament\b"],
    "g&k services": [r"\bg&k services\b", r"\bg&k\b"],
    "prudent overall supply": [r"\bprudent overall supply\b", r"\bprudent overall\b"],
    "city wide maintenance": [r"\bcity wide maintenance\b"],
    "janipro": [r"\bjanipro\b"],
    "janiking": [r"\bjaniking\b", r"\bjani king\b"],
    "coverall": [r"\bcoverall\b"],
    "vanguard cleaning": [r"\bvanguard cleaning\b"],
    "stratus building solutions": [r"\bstratus building solutions\b", r"\bstratus\b"],
    "anago cleaning": [r"\banago cleaning\b", r"\banago\b"],
    "service master clean": [r"\bservice master clean\b", r"\bservicemaster\b"],
    "servpro": [r"\bservpro\b"],
    "belfor": [r"\bbelfor\b"],
    "paul davis restoration": [r"\bpaul davis restoration\b", r"\bpaul davis\b"],
    "rainbow international": [r"\brainbow international\b"],
    "puroclean": [r"\bpuroclean\b"],
    "911 restoration": [r"\b911 restoration\b"],
    "steamatic": [r"\bsteamatic\b"],
    "coit cleaning": [r"\bcoit cleaning\b", r"\bcoit\b"],
    "stanley steemer": [r"\bstanley steemer\b"],
    "chem dry": [r"\bchem dry\b"],
    "oxy fresh": [r"\boxy fresh\b"],
    "zerorez": [r"\bzerorez\b"],
    "heaven's best": [r"\bheaven's best\b", r"\bheavens best\b"],
    "citrus fresh": [r"\bcitrus fresh\b"],
    "green choice": [r"\bgreen choice\b"],
    "all green": [r"\ball green\b"],
    "american carpet cleaning": [r"\bamerican carpet cleaning\b"],
    "pet supply plus": [r"\bpet supply plus\b"],
    "pet supermarket": [r"\bpet supermarket\b"],
    "pet sense": [r"\bpet sense\b"],
    "tractor supply co": [r"\btractor supply co\b", r"\btractor supply\b"],
    "rural king": [r"\brural king\b"],
    "orr's farm supply": [r"\borr's farm supply\b", r"\borrs farm supply\b"],
    "southern states cooperative": [r"\bsouthern states cooperative\b", r"\bsouthern states\b"],
    "agway": [r"\bagway\b"],
    "blue seal feeds": [r"\bblue seal feeds\b", r"\bblue seal\b", r"\bkent nutrition group\b"],
    "poulin grain": [r"\bpoulin grain\b"],
    "nutrena feeds": [r"\bnutrena feeds\b", r"\bnutrena\b", r"\bcargill animal nutrition\b"],
    "purina animal nutrition": [r"\bpurina animal nutrition\b", r"\bpurina\b", r"\bland o'lakes\b", r"\bland o lakes\b"],
    "dmo feeds": [r"\bdmo feeds\b"],
    "tribute equine nutrition": [r"\btribute equine nutrition\b", r"\btribute\b"],
    "progressive nutrition": [r"\bprogressive nutrition\b"],
    "platinum performance": [r"\bplatinum performance\b"],
    "smartpak": [r"\bsmartpak\b", r"\bvalley vet supply\b", r"\bjeffers\b", r"\bstateline tack\b", r"\bhorse\.com\b"],
    "dover saddlery": [r"\bdover saddlery\b", r"\bstate line tack\b"],
    "schneider saddlery": [r"\bschneider saddlery\b"],
    "mary's tack and feed": [r"\bmary's tack and feed\b", r"\bmarys tack and feed\b"],
}


def normalize_merchant(text: str) -> str:
    """Extract and normalize merchant name from receipt text using known patterns with word boundaries."""
    text_lower = text.lower()

    # Try to match known merchant patterns (longest first for specificity)
    for canonical, patterns in sorted(MERCHANT_PATTERNS.items(), key=lambda x: -max(len(p) for p in x[1])):
        for pattern in patterns:
            if re.search(pattern, text_lower):
                return canonical

    # If no known merchant found, use template-based grouping
    # Use first 4 words as a template identifier
    words = text_lower.split()
    if len(words) >= 4:
        return f"template_{'_'.join(words[:4])}"
    return f"template_{'_'.join(words)}"


def extract_merchants_and_group():
    """Extract merchants from all examples and assign group IDs."""
    all_examples = []

    # Process realistic examples
    for category, examples in _REALISTIC_EXAMPLES.items():
        for idx, example in enumerate(examples):
            merchant = normalize_merchant(example)
            all_examples.append({
                "text": example,
                "category": category,
                "merchant": merchant,
                "source_id": f"{category}_{idx}",
                "is_synthetic": True,
                "example_type": "realistic"
            })

    # Process simple examples
    for category, examples in _SIMPLE_EXAMPLES.items():
        for idx, example in enumerate(examples):
            merchant = normalize_merchant(example)
            all_examples.append({
                "text": example,
                "category": category,
                "merchant": merchant,
                "source_id": f"{category}_simple_{idx}",
                "is_synthetic": True,
                "example_type": "simple"
            })

    # Group by merchant
    merchant_groups = defaultdict(list)
    for ex in all_examples:
        merchant_groups[ex["merchant"]].append(ex)

    # Assign group IDs
    group_id = 0
    merchant_to_group = {}
    for merchant in sorted(merchant_groups.keys()):
        merchant_to_group[merchant] = group_id
        group_id += 1

    for ex in all_examples:
        ex["group_id"] = merchant_to_group[ex["merchant"]]

    return all_examples, merchant_groups, merchant_to_group


def analyze_distribution(all_examples, merchant_groups):
    """Analyze the distribution of examples, merchants, and groups per category."""
    print("=" * 80)
    print("DATASET AUDIT: Merchant Group Distribution")
    print("=" * 80)

    category_stats = defaultdict(lambda: {"examples": 0, "merchants": set(), "groups": set()})

    for ex in all_examples:
        cat = ex["category"]
        category_stats[cat]["examples"] += 1
        category_stats[cat]["merchants"].add(ex["merchant"])
        category_stats[cat]["groups"].add(ex["group_id"])

    print(f"{'Category':<30} {'Examples':>8} {'Merchants':>10} {'Groups':>8}")
    print("-" * 60)
    total_examples = 0
    total_merchants = set()
    total_groups = set()

    for cat in sorted(category_stats.keys()):
        stats = category_stats[cat]
        print(f"{cat:<30} {stats['examples']:>8} {len(stats['merchants']):>10} {len(stats['groups']):>8}")
        total_examples += stats['examples']
        total_merchants.update(stats['merchants'])
        total_groups.update(stats['groups'])

    print("-" * 60)
    print(f"{'TOTAL':<30} {total_examples:>8} {len(total_merchants):>10} {len(total_groups):>8}")
    print()

    # Merchant group sizes
    print("Merchant group sizes (number of examples per merchant):")
    group_sizes = defaultdict(int)
    for merchant, examples in merchant_groups.items():
        group_sizes[len(examples)] += 1

    for size in sorted(group_sizes.keys()):
        print(f"  {size} example(s): {group_sizes[size]} merchant(s)")
    print()

    # Merchants with multiple examples
    print("Merchants with >1 example:")
    for merchant, examples in sorted(merchant_groups.items(), key=lambda x: -len(x[1])):
        if len(examples) > 1:
            cats = set(e["category"] for e in examples)
            print(f"  {merchant}: {len(examples)} examples, categories: {sorted(cats)}")
    print()

    return category_stats


def check_duplicates(all_examples, merchant_groups=None):
    """Check for exact and near-duplicate examples."""
    if merchant_groups is None:
        merchant_groups = defaultdict(list)
        for example in all_examples:
            merchant_groups[example["merchant"]].append(example)
    print("=" * 80)
    print("DUPLICATE DETECTION")
    print("=" * 80)

    # Exact duplicates
    text_to_examples = defaultdict(list)
    for ex in all_examples:
        text_to_examples[ex["text"]].append(ex)

    exact_dupes = {text: exs for text, exs in text_to_examples.items() if len(exs) > 1}
    print(f"Exact duplicates: {len(exact_dupes)}")
    for text, exs in exact_dupes.items():
        print(f"  Text: {text[:80]}...")
        for ex in exs:
            print(f"    - {ex['category']} / {ex['merchant']} / {ex['source_id']}")

    # Near duplicates (same merchant, very similar text)
    print("\nNear duplicates (same merchant, high text similarity):")
    for merchant, examples in merchant_groups.items():
        if len(examples) > 1:
            texts = [e["text"] for e in examples]
            for i, t1 in enumerate(texts):
                for j, t2 in enumerate(texts[i+1:], i+1):
                    w1 = set(t1.split())
                    w2 = set(t2.split())
                    if len(w1 | w2) > 0:
                        sim = len(w1 & w2) / len(w1 | w2)
                        if sim > 0.7:
                            print(f"  {merchant}: sim={sim:.2f}")
                            print(f"    1: {t1[:80]}...")
                            print(f"    2: {t2[:80]}...")

    return exact_dupes


if __name__ == "__main__":
    all_examples, merchant_groups, merchant_to_group = extract_merchants_and_group()
    category_stats = analyze_distribution(all_examples, merchant_groups)
    exact_dupes = check_duplicates(all_examples, merchant_groups)
