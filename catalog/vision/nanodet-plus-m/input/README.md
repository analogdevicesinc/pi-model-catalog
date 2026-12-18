# Demo inputs

Six photographs from this catalog's curated Pexels COCO-detection gallery; `vision/ssd-mobilenetv2` and `vision/damo-yolo-ns` ship the same six files byte-identical, and all three models share the COCO-80 label set. All six are from Pexels under the [Pexels licence](https://www.pexels.com/license/): free for commercial use, no attribution required. The photographers are credited below anyway.

| File | Scene | Photo | Photographer |
|------|-------|-------|--------------|
| dog.jpg | golden retriever puppy outdoors | [Pexels 33757042](https://www.pexels.com/photo/adorable-golden-retriever-puppy-sitting-outdoors-33757042/) | [Haberdoedas Photography](https://www.pexels.com/@haberdoedas/) |
| intersection.jpg | bird's-eye intersection with cars and motorbikes | [Pexels 5498582](https://www.pexels.com/photo/aerial-view-of-a-city-road-5498582/) | [LUNA LUNA](https://www.pexels.com/@luna-luna-1821346/) |
| kitchen.jpg | white modern kitchen with appliances | [Pexels 6303121](https://www.pexels.com/photo/white-cabinets-in-the-kitchen-area-6303121/) | [Get Lost Mike](https://www.pexels.com/@michaelgaultphotos/) |
| living-room.jpg | furnished living room, no television in frame | [Pexels 1571469](https://www.pexels.com/photo/gray-couch-and-clear-glass-top-coffee-table-with-black-steel-base-1571469/) | [Viaceslav Kat](https://www.pexels.com/@fotoaibe/) |
| parked-cars.jpg | yellow compact car curbside | [Pexels 32857228](https://www.pexels.com/photo/bright-yellow-car-parked-under-lush-trees-32857228/) | [Kris Møklebust](https://www.pexels.com/@moklebust/) |
| wildlife.jpg | horned antelope and geese in dry habitat | [Pexels 33715707](https://www.pexels.com/photo/diverse-wildlife-gathering-in-natural-habitat-33715707/) | [Antony Z.](https://www.pexels.com/@antony-z-2155402014/) |

## What is in each photograph

None of these six carries an annotation from anyone, so the COCO-80 classes each holds are declared here, by looking at the photograph. Two columns, and the difference between them is load-bearing:

- **Present**: visible in the photograph.
- **Not settled**: classes whose presence cannot be read off the photograph at the size it ships, and classes COCO has no word for.

Anything in neither column is absent. `living-room.jpg` holds no television.

| File | Present | Not settled |
|---|---|---|
| dog.jpg | dog | -- |
| intersection.jpg | car, motorcycle, person, traffic light | bicycle, bus, truck |
| kitchen.jpg | microwave, oven, sink | refrigerator |
| living-room.jpg | chair, couch, potted plant | book, bottle, cup, dining table, vase |
| parked-cars.jpg | car | -- |
| wildlife.jpg | bird | bear, cat, cow, dog, elephant, giraffe, horse, sheep, zebra |

`wildlife.jpg` is why the second column exists. It holds horned antelope, and COCO has no antelope class, so a detector's nearest COCO answer there (`sheep`, `cow`) says more about the label set than about the photograph. The geese and the two dark birds beside them are what `bird` refers to. `kitchen.jpg` is the same shape: the stainless appliance under the near counter is a dishwasher, which COCO also has no class for.
