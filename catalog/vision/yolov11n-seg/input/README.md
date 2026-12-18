# Demo inputs

Ten photographs from Open Images V7, each published on Flickr by its author under the [Creative Commons Attribution 2.0 licence (CC BY 2.0)](https://creativecommons.org/licenses/by/2.0/). Each file is named `<scene>_<Open Images ImageID>.jpg` and is the Open Images copy of the photograph, 1024 pixels on its long side. Two were changed: in `highway_ee2e0a16fc5da0d6.jpg` the rear licence plates of three cars are blurred, and in `street_654e1dbd150d1887.jpg` two printed faces on a roadside poster and an illustrated figure on a second poster are blurred. The other eight are unchanged.

The city avenue in traffic exercises dense multi-instance masks and is the demo default. The road junction and the seafront car park are seen from above, the kind of view a landing-zone check looks at. The other seven cover the rest of the COCO-80 range (animals, sports, household objects), so the do-nothing floor below is measured on ten scenes rather than on a few urban ones, where a fixed set of vehicle and person classes would answer almost perfectly without opening any of them.

| File | Scene | Photograph | Author | Licence |
|------|-------|------------|--------|---------|
| dog_46a739a7d6d7c7e1.jpg | stray dog lying on a paved square, pigeons behind | ["Stray dog. Kiev, Ukraine"](https://www.flickr.com/photos/akras/2260484786) | [Andrey](https://www.flickr.com/people/akras/) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| highway_ee2e0a16fc5da0d6.jpg | mountain motorway under an arched bridge (cars, coaches) | ["DSC00557"](https://www.flickr.com/photos/lyng883/4692101551) | [Lyn Gateley](https://www.flickr.com/people/lyng883/) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| intersection_4e6065d090fb5f7c.jpg | road junction seen from above (cars, a bus, cyclists, a rider pair, a pedestrian) | ["IMG_4006"](https://www.flickr.com/photos/infogibraltar/16259955051) | [InfoGibraltar](https://www.flickr.com/people/infogibraltar/) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| kitchen_ec411105110b2c56.jpg | a retailer's staged product photograph of a kitchen counter (vases of flowers, a platter of fruit, a built-in dishwasher) | ["GE GDF520PGDBB 24" Black Full Console Dishwasher - Energy Star"](https://www.flickr.com/photos/goedekers/13068901523) | [Goedeker's](https://www.flickr.com/people/goedekers/) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| living-room_03283ae91d87a97b.jpg | rendered living room with a sea view (couch, television, shelves of books, plant) | ["Untitled"](https://www.flickr.com/photos/jinkazamah/6889278656) | [jinkazamah](https://www.flickr.com/people/jinkazamah/) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| parked-cars_7508a50e613a0337.jpg | seafront car park from above (cars, vans, a few people walking) | ["Cars in a Car Park"](https://www.flickr.com/photos/oatsy40/8839560613) | [oatsy40](https://www.flickr.com/people/oatsy40/) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| soccer_0a22ab770bbf9ccc.jpg | amateur football match in front of the goal (players, ball) | ["Llanfairpwll. FC v Nefyn Town"](https://www.flickr.com/photos/grassrootsgroundswell/10478781376) | [grassrootsgroundswell](https://www.flickr.com/people/grassrootsgroundswell/) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| street_654e1dbd150d1887.jpg | city avenue in heavy traffic (cars, taxis, buses, traffic light, pedestrians) | ["IMG_2000"](https://www.flickr.com/photos/felipeskroski/3467456323) | [Felipe Skroski](https://www.flickr.com/people/felipeskroski/) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| tennis_e7720a2a5e869f27.jpg | player at the net on an outdoor court (person, tennis racket, ball in flight) | ["tennis : 19h30"](https://www.flickr.com/photos/thierryfanovan/189640475) | [thierryfanovan](https://www.flickr.com/people/thierryfanovan/) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| wildlife_2947f0ba0babf16b.jpg | giraffe, ostrich and two oryx in a wildlife park | ["Wild Animal Park San Diego"](https://www.flickr.com/photos/dailyorganizedchaos/5368736020) | [Bibi's Culinary Journey](https://www.flickr.com/people/dailyorganizedchaos/) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |

## What is in each photograph

None of these ten carries an annotation from anyone, so the COCO-80 classes each holds are declared here, by looking at the photograph. Two columns, and the difference between them is load-bearing:

- **Present**: visible in the photograph.
- **Not settled**: classes whose presence cannot be read off the photograph at the size it ships, and classes COCO has no word for.

Anything in neither column is absent.

| File | Present | Not settled |
|---|---|---|
| dog_46a739a7d6d7c7e1.jpg | bird, dog | bench |
| highway_ee2e0a16fc5da0d6.jpg | bus, car | person, traffic light, truck |
| intersection_4e6065d090fb5f7c.jpg | bicycle, bus, car, motorcycle, person | truck |
| kitchen_ec411105110b2c56.jpg | vase | apple, bowl, dining table, orange, oven, potted plant, refrigerator, sink |
| living-room_03283ae91d87a97b.jpg | book, couch, potted plant, tv | chair, dining table, remote, vase |
| parked-cars_7508a50e613a0337.jpg | car, person | backpack, bus, handbag, traffic light, truck |
| soccer_0a22ab770bbf9ccc.jpg | person, sports ball | backpack, bench |
| street_654e1dbd150d1887.jpg | bus, car, person, traffic light | backpack, bicycle, handbag, motorcycle, truck, umbrella |
| tennis_e7720a2a5e869f27.jpg | person, sports ball, tennis racket | bottle |
| wildlife_2947f0ba0babf16b.jpg | bird, giraffe | bear, cat, cow, dog, elephant, horse, sheep, zebra |

`wildlife_2947f0ba0babf16b.jpg` is why the second column exists. It holds two oryx, and COCO has no antelope class, so a detector's nearest COCO answer there (`sheep`, `cow`) says more about the label set than about the photograph. The ostrich is what `bird` refers to. `kitchen_ec411105110b2c56.jpg` is the same shape: the black appliance under the counter is a dishwasher, which COCO also has no class for, and the yellow fruit on the flat platter could be apples or apricots.
