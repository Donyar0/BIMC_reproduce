"""E0-V2. Run python scripts/eval_knowledge_e0_v2.py --dataset all
Offline pilot, not a 5-shot result. Built-in English phrases are hypotheses,
not annotations. Attribute phrases are class level, other phrases are shared
group priors. Inspect descriptions.json, edit and rerun --descriptions FILE
for one dataset. Set unavailable fields to []. Never tune on test labels.

Full comparisons: missing phrases fall back to baseline. For a fairer
comparison 'common' restricts BOTH candidates and images to classes with all
five fields. Only compare like scopes. A neutral suffix controls BPE length,
not linguistic naturalness. Same-cohort swaps can leave identical descriptions
unchanged; audit changed counts. No image labels used to construct prompts.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import tempfile
import numpy as np

from eval_knowledge_e0 import DATASETS, dump, save_csv

KEYS = ('attribute', 'hierarchy', 'scene', 'relation', 'action_function')
GROUPS = """sea|marine bird,seabird|open ocean,coastline|above waves,near the shore|flying,feeding at sea
wet|waterbird,aquatic bird|wetland,lake|on water,near reeds|swimming,foraging
shore|coastal bird,waterbird|coastline,beach|over water,near waves|flying,foraging
song|songbird,perching bird|woodland,garden|on a branch,among leaves|singing,foraging
scrub|songbird,perching bird|scrubland,woodland edge|among shrubs,on a twig|hopping,foraging
grass|songbird,perching bird|grassland,open field|among grasses,near the ground|walking,foraging
tree|woodland bird,perching bird|forest,woodland|on a trunk,against bark|climbing,searching for insects
wood|forest bird,wild bird|woodland,forest|on a branch,among trees|flying,foraging
aerial|flying bird,wild bird|open sky,open country|above ground,near trees|flying,catching insects
nectar|small bird,nectar feeder|garden,woodland edge|near flowers,above a blossom|hovering,drinking nectar
marsh|songbird,perching bird|marsh,wet meadow|among reeds,near water|perching,foraging
king|fishing bird,wild bird|riverbank,wetland|above water,on a perch|diving,catching fish
crow|songbird,perching bird|open country,woodland|on a branch,on the ground|flying,foraging
fruit|fruit,plant food|orchard,kitchen|on a branch,in a basket|eaten fresh,used in cooking
fish|fish,aquatic animal|underwater,aquatic habitat|below the surface,among aquatic plants|swimming,feeding
human|person,human being|indoors,outdoors|near other people,near furniture|looking around,interacting
wild|mammal,wild animal|woodland,open country|on the ground,near vegetation|walking,foraging
forest|mammal,wild animal|forest,woodland|among trees,near foliage|climbing,feeding
water|aquatic mammal,mammal|waterfront,aquatic habitat|in water,near the surface|swimming,diving
marine|marine animal,aquatic animal|ocean,underwater|below the surface,in sea water|swimming,feeding
bug|insect,invertebrate|garden,meadow|on a leaf,among plants|crawling,feeding
fly|insect,pollinator|garden,meadow|on a flower,among blossoms|flying,collecting nectar
seat|furniture,household item|home,indoor room|on the floor,near a wall|supporting a person,used for resting
home|household item,furnishing|home,indoor room|near a wall,inside a room|-
dish|container,kitchenware|kitchen,dining room|on a table,on a counter|holding food,serving food
vessel|container,drinkware|kitchen,dining room|on a table,in a hand|holding liquid,used for drinking
road|vehicle,land transport|street,roadway|on pavement,beside a curb|moving,transporting people
build|building,architectural structure|outdoors,built environment|against the sky,above ground|providing shelter,enclosing space
desert|mammal,land animal|dry grassland,open country|on the ground,near shrubs|walking,running
pet|mammal,domestic animal|home,garden|on the ground,near people|running,resting
dog|domestic canine,pet animal|home,park|beside a person,on the ground|running,playing
rept|reptile,vertebrate|outdoors,natural habitat|on the ground,near vegetation|moving,basking
sky|natural feature,scenery|outdoors,open landscape|above the horizon,against the sky|-
plant|woody plant,vegetation|park,woodland|rooted in soil,above the ground|growing,providing shade
flower|flowering plant,plant|garden,outdoors|on a stem,among leaves|blooming,growing
fungi|fungus,organism|woodland,forest floor|in soil,among leaves|growing,releasing spores
crust|crustacean,invertebrate|seabed,underwater|on the bottom,near rocks|crawling,feeding
small|invertebrate,small animal|garden,outdoors|on the ground,among leaves|crawling,moving
device|electronic device,equipment|indoors,office|on a desk,near a person|-
farm|machine,equipment|outdoors,open field|on the ground,near grass|moving,cutting vegetation
ship|watercraft,vessel|open water,harbor|on water,near the shore|sailing,transporting people
box|container,storage item|indoors,storage area|on a surface,near other objects|holding items,used for storage
wear|clothing,garment|indoors,outdoors|on a person,against the body|worn as clothing,covering the body
music|musical instrument,instrument|concert hall,music room|near a musician,on a platform|making music,producing sound
shop|retail space,business|commercial area,town|near a street,among buildings|selling items,displaying goods
sport|gymnastics apparatus,sports equipment|gymnasium,indoor arena|above a mat,between supports|supporting a gymnast,used for exercise
kitchen|cookware,kitchen utensil|kitchen,cooking area|on a stove,on a counter|cooking food,heating ingredients
food|prepared food,dish|kitchen,dining area|on a table,near utensils|served as food,eaten at meals
field|landscape,natural feature|outdoors,open country|below the sky,near the horizon|-
clean|cleaning item,household item|kitchen,home|beside a sink,on a counter|wiping surfaces,absorbing liquid
waste|vehicle,land transport|street,roadway|on pavement,beside a curb|moving,collecting waste
seaweed|marine organism,sea life|ocean,underwater|below the surface,in sea water|-
cloth|personal item,accessory|indoors,outdoors|near a person,against the body|-
way|infrastructure,built structure|outdoors,transport network|near traffic,above ground|-
show|entertainment equipment,public installation|entertainment venue,public space|above ground,near a crowd|-"""
CLASSES = """cub200|Black footed Albatross|sea|dark plumage,pale face patch
cub200|Laysan Albatross|sea|white head,dark upper wings
cub200|Sooty Albatross|sea|smoky brown plumage,slender wings
cub200|Groove billed Ani|wood|black plumage,deep curved bill
cub200|Crested Auklet|sea|forward curling crest,orange bill
cub200|Least Auklet|sea|tiny body,stubby bill
cub200|Parakeet Auklet|sea|curved orange bill,white facial plume
cub200|Rhinoceros Auklet|sea|thick orange bill,white facial plumes
cub200|Brewer Blackbird|crow|dark glossy plumage,pointed bill
cub200|Red winged Blackbird|marsh|red shoulder patch,dark wings
cub200|Rusty Blackbird|marsh|rusty feather edges,pale eye
cub200|Yellow headed Blackbird|marsh|bright yellow hood,dark body
cub200|Bobolink|grass|pale nape,striped back
cub200|Indigo Bunting|scrub|deep blue plumage,conical bill
cub200|Lazuli Bunting|scrub|blue head,orange breast
cub200|Painted Bunting|scrub|multicolored plumage,conical bill
cub200|Cardinal|scrub|pointed crest,thick red bill
cub200|Spotted Catbird|wood|green wings,spotted breast
cub200|Gray Catbird|scrub|slate gray plumage,black cap
cub200|Yellow breasted Chat|scrub|bright yellow chest,white spectacles
cub200|Eastern Towhee|scrub|rusty sides,dark hood
cub200|Chuck will Widow|wood|mottled brown plumage,wide mouth
cub200|Brandt Cormorant|sea|dark body,blue throat patch
cub200|Red faced Cormorant|sea|bare red facial skin,dark plumage
cub200|Pelagic Cormorant|sea|slender neck,glossy plumage
cub200|Bronzed Cowbird|crow|bronze sheen,red eye
cub200|Shiny Cowbird|crow|glossy dark feathers,stout bill
cub200|Brown Creeper|tree|streaked brown back,slender curved bill
cub200|American Crow|crow|black feathers,stout bill
cub200|Fish Crow|crow|black plumage,fan shaped tail
cub200|Black billed Cuckoo|wood|dark bill,red eye ring
cub200|Mangrove Cuckoo|wood|long tail,buff underparts
cub200|Yellow billed Cuckoo|wood|yellow lower bill,spotted tail
cub200|Gray crowned Rosy Finch|song|gray crown,pink flanks
cub200|Purple Finch|song|raspberry wash,heavy bill
cub200|Northern Flicker|tree|spotted belly,black breast band
cub200|Acadian Flycatcher|song|olive back,pale eye ring
cub200|Great Crested Flycatcher|song|raised crest,yellow belly
cub200|Least Flycatcher|song|white eye ring,short bill
cub200|Olive sided Flycatcher|wood|dark sides,white central breast
cub200|Scissor tailed Flycatcher|scrub|long forked tail,pale gray head
cub200|Vermilion Flycatcher|scrub|vivid red chest,dark eye mask
cub200|Yellow bellied Flycatcher|song|yellow underside,olive upperparts
cub200|Frigatebird|sea|forked tail,long angular wings
cub200|Northern Fulmar|sea|tubular nostrils,gray wings
cub200|Gadwall|wet|gray patterned body,white wing patch
cub200|American Goldfinch|scrub|yellow body,black wings
cub200|European Goldfinch|scrub|red face,yellow wing band
cub200|Boat tailed Grackle|marsh|long keel shaped tail,dark feathers
cub200|Eared Grebe|wet|golden ear plumes,dark head
cub200|Horned Grebe|wet|yellow head tufts,reddish neck
cub200|Pied billed Grebe|wet|short thick bill,brown body
cub200|Western Grebe|wet|long white neck,black cap
cub200|Blue Grosbeak|scrub|blue body,chestnut wing bars
cub200|Evening Grosbeak|song|heavy pale bill,yellow eyebrow
cub200|Pine Grosbeak|song|thick curved bill,gray wings
cub200|Rose breasted Grosbeak|song|red chest patch,thick pale bill
cub200|Pigeon Guillemot|sea|red feet,white wing patch
cub200|California Gull|shore|gray back,dark bill markings
cub200|Glaucous winged Gull|shore|pale gray wingtips,white head
cub200|Heermann Gull|shore|gray body,red bill
cub200|Herring Gull|shore|pale gray wings,yellow bill
cub200|Ivory Gull|sea|white plumage,black legs
cub200|Ring billed Gull|shore|dark bill ring,gray wings
cub200|Slaty backed Gull|shore|dark gray back,pink legs
cub200|Western Gull|shore|dark wings,yellow bill
cub200|Anna Hummingbird|nectar|pink crown,green back
cub200|Ruby throated Hummingbird|nectar|red throat,green upperparts
cub200|Rufous Hummingbird|nectar|rusty sides,slim bill
cub200|Green Violetear|nectar|green plumage,violet ear patch
cub200|Long tailed Jaeger|sea|long central tail feathers,dark cap
cub200|Pomarine Jaeger|sea|broad wings,twisted tail feathers
cub200|Blue Jay|song|blue crest,black necklace
cub200|Florida Jay|scrub|blue head,gray back
cub200|Green Jay|wood|green back,blue crown
cub200|Dark eyed Junco|scrub|gray hood,white outer tail feathers
cub200|Tropical Kingbird|scrub|yellow belly,gray head
cub200|Gray Kingbird|scrub|gray back,dark eye mask
cub200|Belted Kingfisher|king|shaggy crest,blue breast band
cub200|Green Kingfisher|king|green upperparts,long straight bill
cub200|Pied Kingfisher|king|black and white plumage,pointed bill
cub200|Ringed Kingfisher|king|chestnut belly,blue gray head
cub200|White breasted Kingfisher|king|white throat,bright blue wings
cub200|Red legged Kittiwake|sea|red legs,short yellow bill
cub200|Horned Lark|grass|black ear tufts,yellow face
cub200|Pacific Loon|wet|dark throat,gray neck
cub200|Mallard|wet|broad flat bill,blue wing patch
cub200|Western Meadowlark|grass|yellow breast,black chest band
cub200|Hooded Merganser|wet|fan shaped crest,narrow bill
cub200|Red breasted Merganser|wet|shaggy crest,long red bill
cub200|Mockingbird|scrub|gray plumage,white wing patches
cub200|Nighthawk|aerial|long pointed wings,white wing bars
cub200|Clark Nutcracker|crow|gray body,black wings
cub200|White breasted Nuthatch|tree|white face,blue gray back
cub200|Baltimore Oriole|song|orange underparts,black hood
cub200|Hooded Oriole|song|orange hood,dark throat
cub200|Orchard Oriole|song|chestnut body,black hood
cub200|Scott Oriole|scrub|yellow belly,black upperparts
cub200|Ovenbird|wood|streaked breast,orange crown stripe
cub200|Brown Pelican|shore|large throat pouch,brown plumage
cub200|White Pelican|wet|large orange bill,white body
cub200|Western Wood Pewee|song|gray breast,two wing bars
cub200|Sayornis|scrub|upright posture,slender bill
cub200|American Pipit|grass|streaky chest,thin bill
cub200|Whip poor Will|wood|mottled gray feathers,wide mouth
cub200|Horned Puffin|sea|orange bill,white face
cub200|Common Raven|crow|shaggy throat,wedge shaped tail
cub200|White necked Raven|crow|pale nape,heavy bill
cub200|American Redstart|song|orange wing patches,dark tail
cub200|Geococcyx|-|long legs,long raised tail
cub200|Loggerhead Shrike|scrub|black mask,hooked bill
cub200|Great Grey Shrike|scrub|gray back,black eye mask
cub200|Baird Sparrow|grass|ochre face,streaked necklace
cub200|Black throated Sparrow|scrub|black throat,white eyebrow
cub200|Brewer Sparrow|scrub|finely streaked crown,small bill
cub200|Chipping Sparrow|scrub|rusty cap,black eye stripe
cub200|Clay colored Sparrow|scrub|pale crown stripe,gray neck
cub200|House Sparrow|crow|brown streaked back,short conical bill
cub200|Field Sparrow|scrub|pink bill,rusty crown
cub200|Fox Sparrow|scrub|rusty tail,spotted chest
cub200|Grasshopper Sparrow|grass|flat head,buff breast
cub200|Harris Sparrow|scrub|black bib,pink bill
cub200|Henslow Sparrow|grass|olive face,streaked chest
cub200|Le Conte Sparrow|grass|orange face,fine streaks
cub200|Lincoln Sparrow|scrub|buff chest band,fine streaks
cub200|Nelson Sharp tailed Sparrow|marsh|orange facial markings,gray cheek
cub200|Savannah Sparrow|grass|yellow eyebrow,streaked breast
cub200|Seaside Sparrow|marsh|gray body,yellow facial patch
cub200|Song Sparrow|scrub|streaked chest,central dark spot
cub200|Tree Sparrow|scrub|rusty cap,dark breast spot
cub200|Vesper Sparrow|grass|white outer tail feathers,streaked back
cub200|White crowned Sparrow|scrub|bold crown stripes,pale bill
cub200|White throated Sparrow|scrub|white throat patch,yellow lores
cub200|Cape Glossy Starling|crow|glossy blue green plumage,yellow eye
cub200|Bank Swallow|aerial|brown breast band,white belly
cub200|Barn Swallow|aerial|deeply forked tail,rust colored throat
cub200|Cliff Swallow|aerial|pale forehead,buff rump
cub200|Tree Swallow|aerial|iridescent blue back,white belly
cub200|Scarlet Tanager|song|red body,black wings
cub200|Summer Tanager|song|red plumage,pale bill
cub200|Artic Tern|shore|black cap,long forked tail
cub200|Black Tern|wet|black body,gray wings
cub200|Caspian Tern|shore|thick red bill,black cap
cub200|Common Tern|shore|red bill with dark tip,gray back
cub200|Elegant Tern|shore|slender orange bill,shaggy crest
cub200|Forsters Tern|shore|white tail,dark eye patch
cub200|Least Tern|shore|white forehead,yellow bill
cub200|Green tailed Towhee|scrub|olive tail,rusty crown
cub200|Brown Thrasher|scrub|rusty back,streaked belly
cub200|Sage Thrasher|scrub|pale eyes,spotted breast
cub200|Black capped Vireo|scrub|black cap,white spectacles
cub200|Blue headed Vireo|song|gray hood,white spectacles
cub200|Philadelphia Vireo|song|yellow throat,dark eye line
cub200|Red eyed Vireo|song|reddish eye,white eyebrow
cub200|Warbling Vireo|song|pale eyebrow,gray green back
cub200|White eyed Vireo|scrub|pale iris,yellow spectacles
cub200|Yellow throated Vireo|song|yellow chest,yellow spectacles
cub200|Bay breasted Warbler|song|chestnut sides,cream neck patch
cub200|Black and white Warbler|song|striped plumage,slender bill
cub200|Black throated Blue Warbler|song|blue back,black throat
cub200|Blue winged Warbler|scrub|yellow body,black eye line
cub200|Canada Warbler|song|dark necklace,yellow belly
cub200|Cape May Warbler|song|chestnut cheek,streaked breast
cub200|Cerulean Warbler|song|blue upperparts,white wing bars
cub200|Chestnut sided Warbler|scrub|chestnut flanks,yellow crown
cub200|Golden winged Warbler|scrub|golden crown,black throat patch
cub200|Hooded Warbler|song|black hood,yellow face
cub200|Kentucky Warbler|song|yellow underside,black cheek stripe
cub200|Magnolia Warbler|song|striped sides,yellow rump
cub200|Mourning Warbler|scrub|gray hood,yellow belly
cub200|Myrtle Warbler|song|yellow rump,white throat
cub200|Nashville Warbler|scrub|gray head,white eye ring
cub200|Orange crowned Warbler|scrub|olive plumage,faint eye line
cub200|Palm Warbler|scrub|rusty crown,yellow undertail
cub200|Pine Warbler|song|olive back,yellow chest
cub200|Prairie Warbler|scrub|dark flank streaks,yellow face
cub200|Prothonotary Warbler|marsh|golden head,blue gray wings
cub200|Swainson Warbler|song|brown cap,buffy eyebrow
cub200|Tennessee Warbler|song|gray head,green back
cub200|Wilson Warbler|scrub|black cap,yellow body
cub200|Worm eating Warbler|song|dark head stripes,olive back
cub200|Yellow Warbler|song|bright yellow body,reddish streaks
cub200|Northern Waterthrush|marsh|streaked underparts,pale eyebrow
cub200|Louisiana Waterthrush|marsh|broad white eyebrow,pink legs
cub200|Bohemian Waxwing|song|pointed crest,rusty undertail
cub200|Cedar Waxwing|song|dark mask,yellow tail tip
cub200|American Three toed Woodpecker|tree|barred back,yellow crown
cub200|Pileated Woodpecker|tree|red crest,long neck
cub200|Red bellied Woodpecker|tree|striped back,red nape
cub200|Red cockaded Woodpecker|tree|white cheek,barred back
cub200|Red headed Woodpecker|tree|red head,white wing panels
cub200|Downy Woodpecker|tree|short bill,white back
cub200|Bewick Wren|scrub|long white eyebrow,raised tail
cub200|Cactus Wren|scrub|spotted breast,white eyebrow
cub200|Carolina Wren|scrub|reddish brown back,white eyebrow
cub200|House Wren|scrub|plain brown plumage,barred tail
cub200|Marsh Wren|marsh|striped back,white eyebrow
cub200|Rock Wren|scrub|pale belly,speckled back
cub200|Winter Wren|wood|short raised tail,dark brown body
cub200|Common Yellowthroat|marsh|black facial mask,yellow throat
cifar100|apple|fruit|rounded skin,short stem
cifar100|aquarium fish|fish|colorful scales,small fins
cifar100|baby|human|small body,round cheeks
cifar100|bear|wild|thick fur,rounded ears
cifar100|beaver|water|broad flat tail,brown coat
cifar100|bed|seat|soft mattress,rectangular frame
cifar100|bee|fly|striped abdomen,transparent wings
cifar100|beetle|bug|hard wing covers,six legs
cifar100|bicycle|road|two wheels,handlebars
cifar100|bottle|vessel|narrow neck,wide base
cifar100|bowl|dish|rounded rim,deep curved sides
cifar100|boy|human|young face,small build
cifar100|bridge|way|long span,raised deck
cifar100|bus|road|many windows,large wheels
cifar100|butterfly|fly|patterned wings,slender antennae
cifar100|camel|desert|humped back,long neck
cifar100|can|box|cylindrical body,metal surface
cifar100|castle|build|stone walls,tall towers
cifar100|caterpillar|bug|segmented body,many tiny legs
cifar100|cattle|desert|heavy body,broad muzzle
cifar100|chair|seat|raised seat,upright back
cifar100|chimpanzee|forest|dark hair,long arms
cifar100|clock|home|circular dial,numbered face
cifar100|cloud|sky|fluffy outline,pale mass
cifar100|cockroach|bug|long antennae,flat oval body
cifar100|couch|seat|soft cushions,wide backrest
cifar100|crab|crust|broad shell,two claws
cifar100|crocodile|rept|long snout,armored scales
cifar100|cup|vessel|open rim,small handle
cifar100|dinosaur|-|long tail,large body
cifar100|dolphin|marine|curved dorsal fin,streamlined body
cifar100|elephant|desert|long trunk,large ears
cifar100|flatfish|fish|flattened body,asymmetric eyes
cifar100|forest|-|dense foliage,many trunks
cifar100|fox|wild|pointed ears,bushy tail
cifar100|girl|human|young face,small build
cifar100|hamster|pet|round body,short legs
cifar100|house|build|pitched roof,windows
cifar100|kangaroo|desert|powerful hind legs,long tail
cifar100|keyboard|device|rows of keys,flat rectangular base
cifar100|lamp|home|light bulb,shaped shade
cifar100|lawn mower|farm|small wheels,long handle
cifar100|leopard|desert|spotted coat,long tail
cifar100|lion|desert|tawny fur,large paws
cifar100|lizard|rept|scaly skin,long tail
cifar100|lobster|crust|long antennae,segmented tail
cifar100|man|human|adult face,adult build
cifar100|maple tree|plant|lobed leaves,branching trunk
cifar100|motorcycle|road|two wheels,exposed engine
cifar100|mountain|sky|steep slopes,high peak
cifar100|mouse|wild|long thin tail,small rounded ears
cifar100|mushroom|fungi|rounded cap,short stalk
cifar100|oak tree|plant|broad crown,lobed leaves
cifar100|orange|fruit|round citrus fruit,dimpled peel
cifar100|orchid|flower|symmetrical petals,central lip
cifar100|otter|water|sleek fur,long tapering tail
cifar100|palm tree|plant|long fronds,tall trunk
cifar100|pear|fruit|narrow top,rounded base
cifar100|pickup truck|road|open cargo bed,large wheels
cifar100|pine tree|plant|needle shaped leaves,conical crown
cifar100|plain|field|flat terrain,wide horizon
cifar100|plate|dish|flat center,raised rim
cifar100|poppy|flower|thin petals,dark center
cifar100|porcupine|wild|sharp quills,rounded body
cifar100|possum|forest|pointed snout,long tail
cifar100|rabbit|pet|long ears,soft fur
cifar100|raccoon|wild|dark facial mask,ringed tail
cifar100|ray|marine|broad flat fins,thin tail
cifar100|road|way|paved surface,long strip
cifar100|rocket|-|pointed nose,cylindrical body
cifar100|rose|flower|layered petals,thorny stem
cifar100|sea|-|blue surface,rolling waves
cifar100|seal|water|smooth coat,short flippers
cifar100|shark|marine|dorsal fin,pointed snout
cifar100|shrew|wild|pointed snout,tiny eyes
cifar100|skunk|wild|white stripe,dark fur
cifar100|skyscraper|build|many windows,tall facade
cifar100|snail|small|spiral shell,soft body
cifar100|snake|rept|elongated body,scaly skin
cifar100|spider|small|eight legs,two body sections
cifar100|squirrel|forest|bushy tail,small paws
cifar100|streetcar|road|overhead wires,rail wheels
cifar100|sunflower|flower|yellow petals,large dark center
cifar100|sweet pepper|fruit|glossy skin,lobed shape
cifar100|table|home|flat top,supporting legs
cifar100|tank|-|-
cifar100|telephone|device|handset,number keys
cifar100|television|device|large screen,rectangular frame
cifar100|tiger|wild|dark stripes,orange coat
cifar100|tractor|-|large rear wheels,heavy tires
cifar100|train|-|linked carriages,rail wheels
cifar100|trout|fish|spotted scales,streamlined body
cifar100|tulip|flower|cup shaped bloom,long stem
cifar100|turtle|rept|hard shell,short legs
cifar100|wardrobe|home|tall doors,wooden panels
cifar100|whale|marine|broad tail flukes,massive body
cifar100|willow tree|plant|drooping branches,narrow leaves
cifar100|wolf|wild|pointed ears,gray coat
cifar100|woman|human|adult face,adult build
cifar100|worm|small|elongated body,soft skin
miniimagenet|house finch|song|streaked flanks,short conical bill
miniimagenet|robin|song|orange breast,dark head
miniimagenet|triceratops|-|three horns,bony frill
miniimagenet|green mamba|rept|green scales,slender body
miniimagenet|harvestman|small|thin long legs,compact body
miniimagenet|toucan|wood|oversized colorful bill,dark plumage
miniimagenet|goose|wet|long neck,webbed feet
miniimagenet|jellyfish|seaweed|translucent bell,trailing tentacles
miniimagenet|nematode|-|thin cylindrical body,tapered ends
miniimagenet|king crab|crust|spiny shell,long legs
miniimagenet|dugong|marine|rounded snout,gray body
miniimagenet|Walker hound|dog|floppy ears,tricolored coat
miniimagenet|Ibizan hound|dog|large upright ears,lean frame
miniimagenet|Saluki|dog|feathered ears,slender legs
miniimagenet|golden retriever|dog|long golden coat,floppy ears
miniimagenet|Gordon setter|dog|black and tan coat,feathered ears
miniimagenet|komondor|dog|corded white coat,shaggy face
miniimagenet|boxer|dog|short muzzle,muscular frame
miniimagenet|Tibetan mastiff|dog|dense mane,large frame
miniimagenet|French bulldog|dog|upright bat ears,flat muzzle
miniimagenet|malamute|dog|thick coat,plumed tail
miniimagenet|dalmatian|dog|dark spots,white coat
miniimagenet|Newfoundland|dog|thick dark coat,broad head
miniimagenet|miniature poodle|dog|curly fur,small build
miniimagenet|white wolf|wild|pale fur,pointed ears
miniimagenet|African hunting dog|desert|mottled coat,large round ears
miniimagenet|Arctic fox|wild|thick pale coat,small ears
miniimagenet|lion|desert|tawny fur,large paws
miniimagenet|meerkat|desert|dark eye patches,slender body
miniimagenet|ladybug|bug|spotted wing covers,rounded body
miniimagenet|rhinoceros beetle|bug|prominent horn,shiny shell
miniimagenet|ant|bug|narrow waist,bent antennae
miniimagenet|black footed ferret|wild|dark eye mask,elongated body
miniimagenet|three toed sloth|forest|long curved claws,shaggy coat
miniimagenet|rock beauty|marine|yellow scales,large black patch
miniimagenet|aircraft carrier|-|-
miniimagenet|ashcan|box|open top,cylindrical bin
miniimagenet|barrel|box|curved sides,circular lid
miniimagenet|beer bottle|vessel|narrow neck,colored glass
miniimagenet|bookshop|shop|rows of shelves,stacks of books
miniimagenet|cannon|-|-
miniimagenet|carousel|show|circular platform,ornate canopy
miniimagenet|carton|box|folded cardboard,rectangular sides
miniimagenet|catamaran|ship|twin hulls,tall mast
miniimagenet|chime|home|hanging tubes,thin cords
miniimagenet|clog|cloth|thick sole,rounded toe
miniimagenet|cocktail shaker|vessel|metal cylinder,removable cap
miniimagenet|combination lock|-|numbered dial,curved shackle
miniimagenet|crate|box|rigid sides,rectangular frame
miniimagenet|cuirass|-|-
miniimagenet|dishrag|clean|absorbent fabric,soft folds
miniimagenet|dome|build|curved roof,rounded silhouette
miniimagenet|electric guitar|music|strings,solid body
miniimagenet|file|home|stacked drawers,metal cabinet
miniimagenet|fire screen|home|mesh panel,upright frame
miniimagenet|frying pan|kitchen|shallow round base,long handle
miniimagenet|garbage truck|waste|bulky rear compartment,large wheels
miniimagenet|hair slide|cloth|small clip,decorative surface
miniimagenet|holster|-|-
miniimagenet|horizontal bar|sport|single raised rod,vertical posts
miniimagenet|hourglass|home|two glass bulbs,narrow waist
miniimagenet|iPod|device|small screen,circular controls
miniimagenet|lipstick|cloth|colored stick,small tube
miniimagenet|miniskirt|wear|short hem,waistband
miniimagenet|missile|-|-
miniimagenet|mixing bowl|dish|deep curved sides,wide opening
miniimagenet|oboe|music|thin dark tube,silver keys
miniimagenet|organ|music|rows of keys,multiple pipes
miniimagenet|parallel bars|sport|two raised rails,vertical supports
miniimagenet|pencil box|box|long narrow case,hinged lid
miniimagenet|photocopier|device|paper tray,flat lid
miniimagenet|poncho|wear|loose fabric,head opening
miniimagenet|prayer rug|home|patterned fabric,rectangular border
miniimagenet|reel|-|round spool,wound line
miniimagenet|school bus|road|yellow body,rows of windows
miniimagenet|scoreboard|show|large numbers,rectangular display
miniimagenet|slot|-|colorful display,rows of symbols
miniimagenet|snorkel|-|curved tube,mouthpiece
miniimagenet|solar dish|-|reflective panels,concave shape
miniimagenet|spider web|-|fine strands,radial pattern
miniimagenet|stage|show|raised platform,bright lights
miniimagenet|tank|-|-
miniimagenet|theater curtain|home|heavy folds,large fabric panels
miniimagenet|tile roof|-|overlapping rows,sloping surface
miniimagenet|tobacco shop|shop|display shelves,storefront
miniimagenet|unicycle|road|single wheel,raised saddle
miniimagenet|upright|music|vertical case,black and white keys
miniimagenet|vase|home|narrow neck,decorative body
miniimagenet|wok|kitchen|rounded bottom,deep sloping sides
miniimagenet|worm fence|-|zigzag layout,stacked rails
miniimagenet|yawl|ship|two masts,triangular sails
miniimagenet|street sign|way|lettering,flat panel
miniimagenet|consomme|food|clear broth,pale liquid
miniimagenet|trifle|food|colorful layers,creamy topping
miniimagenet|hotdog|food|long bun,cylindrical filling
miniimagenet|orange|fruit|round citrus fruit,dimpled peel
miniimagenet|cliff|field|steep rock face,sharp edge
miniimagenet|coral reef|-|branching formations,colorful underwater surface
miniimagenet|bolete|fungi|thick stem,rounded cap
miniimagenet|ear|-|rows of kernels,green husk"""


def defaults(dataset):
    groups = dict(line.split('|', 1) for line in GROUPS.splitlines())
    groups['-'] = '-|-|-|-'
    rows = []
    for line in CLASSES.splitlines():
        ds, name, group, attribute = line.split('|')
        if ds != dataset:
            continue
        values = [attribute] + groups[group].split('|')
        assert len(values) == len(KEYS)
        row = dict(name=name, group=group)
        for key, value in zip(KEYS, values):
            row[key] = [] if value == '-' else value.split(',')
        rows.append(row)
    return rows


def validate(rows, names):
    if len(set(names)) != len(names) or [r['name'] for r in rows] != names:
        raise ValueError('Class name or order mismatch. Use the exported dataset order.')
    for row in rows:
        for key in KEYS:
            items = row[key]
            if not isinstance(items, list) or len(items) not in (0, 2):
                raise ValueError((row['name'], key, 'expected zero or two phrases'))
            clean = set()
            for phrase in items:
                if not isinstance(phrase, str) or not phrase.strip():
                    raise ValueError((row['name'], key, phrase))
                clean.add(phrase.strip().casefold())
                if re.search(r'\b'+re.escape(row['name'])+r'\b', phrase, re.I):
                    raise ValueError(('label leakage', row['name'], key, phrase))
            if len(clean) != len(items):
                raise ValueError(('duplicate', row['name'], key))


def donors(tasks, available, text, seed):
    """Random cycles and one-to-one greedy nearest swaps within arrival cohorts."""
    rng = np.random.default_rng(seed)
    random = np.arange(len(text))
    near = random.copy()
    for task in tasks:
        ids = np.asarray(task)[available[task]]
        if len(ids) < 2:
            continue
        perm = rng.permutation(ids)
        random[perm] = np.roll(perm, 1)
        left = list(ids)
        while len(left) >= 2:
            sim = text[left] @ text[left].T
            np.fill_diagonal(sim, -np.inf)
            i, j = np.unravel_index(sim.argmax(), sim.shape)
            a, b = left[i], left[j]
            near[a], near[b] = b, a
            left.remove(a)
            left.remove(b)
        if left:
            c = left[0]
            rest = ids[ids != c]
            a = rest[(text[rest] @ text[c]).argmax()]
            near[c], near[a] = near[a], c
    return random, near


def neutral(prefix, size, length, unrelated=False):
    # Each filler word is a single token in OpenAI CLIP. Check exact length.
    words = 'the subject in this photo as seen in this image'.split()
    if unrelated:
        words = 'a calendar and a dictionary beside a notebook'.split()
    count = size - length(prefix + '.')
    phrase = ' '.join((words * 8)[:count])
    prompt = prefix + phrase + '.'
    if count <= 0 or length(prompt) != size:
        raise ValueError(('neutral token mismatch', prompt, size))
    return prompt


def experiment(rows, tasks, x, y, text, encode, length, out, args):
    names = [r['name'] for r in rows]
    validate(rows, names)
    ids = np.arange(len(rows))
    if not np.array_equal(np.concatenate(tasks), ids) or not np.array_equal(np.unique(y), ids):
        raise ValueError('Expected consecutive labels with test coverage')
    masks = {k: np.array([bool(r[k]) for r in rows]) for k in KEYS}
    common = np.logical_and.reduce(list(masks.values()))
    if common[tasks[0]].sum() < 2:
        raise ValueError('Need at least two common base classes')
    dump(out/'descriptions.json', rows)
    dump(out/'coverage.json', {k: np.flatnonzero(v).tolist()
                               for k, v in dict(masks, common=common).items()})
    sessions, audit, pairs, overlap, probes = [], [], [], [], []
    baseline = x @ text.T
    base_end = len(tasks[0])
    reference = {}
    attr = {}
    ends = np.cumsum(list(map(len, tasks)))
    if args.samples:
        (out/'samples').mkdir()

    def evaluate(method, scores, scopes=('full', 'common')):
        for scope in scopes:
            mask = common if scope == 'common' else np.ones(len(rows), bool)
            for t, end in enumerate(ends):
                classes = ids[mask & (ids < end)]
                ix = np.flatnonzero(mask[y] & (y < end))
                target = y[ix]
                s = scores[np.ix_(ix, classes)]
                pred = classes[s.argmax(1)]
                tied = (s == s.max(1, keepdims=True)).sum(1)
                idx = np.arange(len(ix)), np.searchsorted(classes, target)
                true = s[idx].copy()
                s[idx] = -np.inf
                competitor = classes[s.argmax(1)]
                rival = s.max(1)
                ok = pred == target
                key = scope, t
                if method == 'classname':
                    reference[key] = pred
                old = reference[key]
                was = old == target
                if method == 'attribute_added':
                    attr[key] = ok
                fixed = ok & ~was
                broken = was & ~ok
                novel = target >= base_end

                def rate(event, selected):
                    return float(100*event[selected].mean()) if selected.any() else None

                sessions.append(dict(scope=scope, session=t, method=method, n=len(ix),
                    candidates=len(classes), acc=100*ok.mean(), delta_pp=100*(ok.mean()-was.mean()),
                    tie_adjusted=100*np.mean((true >= rival)/tied), tie_pct=100*(tied > 1).mean(),
                    corrected=int(fixed.sum()), damaged=int(broken.sum()),
                    true_score=true.mean(), rival_score=rival.mean(), margin=(true-rival).mean(),
                    base_acc=rate(ok, ~novel), novel_acc=rate(ok, novel),
                    novel_to_base=rate(pred < base_end, novel), base_to_novel=rate(pred >= base_end, ~novel)))
                if t != len(tasks)-1:
                    continue
                if args.samples:
                    np.savez_compressed(out/'samples'/f'{scope}_{method}.npz', index=ix, label=target,
                        pred=pred, baseline=old, competitor=competitor, margin=true-rival, ties=tied)
                if key in attr and not method.endswith('_only'):
                    pool = ~was & ~attr[key]
                    overlap.append(dict(scope=scope, method=method, both_wrong=int(pool.sum()),
                        recovered=int((pool & ok).sum()), lost_vs_attribute=int((attr[key] & ~ok).sum())))
                if scope == 'full':
                    for event, selected, other in [('fixed', fixed, old), ('broken', broken, pred)]:
                        codes, counts = np.unique(target[selected]*len(rows)+other[selected], return_counts=True)
                        for code, count in zip(codes, counts):
                            a, b = divmod(int(code), len(rows))
                            pairs.append(dict(method=method, event=event, truth=names[a],
                                              confusion=names[b], count=count))

    evaluate('classname', baseline)
    for key in KEYS:
        active = masks[key]
        descriptions = [', '.join(row[key]) for row in rows]
        variants = {'added': ids, 'neutral': ids, 'unrelated': ids, 'only': ids}
        for i in range(args.shuffles):
            random, near = donors(tasks, active, text, args.seed+i)
            variants['shuffle'+str(i)] = random
        variants['near'] = near
        for mode, src in variants.items():
            tag = key+'_'+mode
            prompts = []
            for c in ids[active]:
                j = src[c]
                prefix = 'a photo of a '+('subject' if mode == 'only' else names[c])+', '
                prompt = prefix + descriptions[j] + '.'
                if mode in ('neutral','unrelated'):
                    prompt = neutral(prefix, length(prompt), length, mode == 'unrelated')
                prompts.append(prompt)
                audit.append(dict(method=tag, class_id=c, name=names[c], donor=names[j],
                    changed=descriptions[c] != descriptions[j], tokens=length(prompt), prompt=prompt))
            vectors = text.copy()
            vectors[active] = encode(prompts)
            scores = x @ vectors.T
            evaluate(tag, scores, ('common',) if mode == 'only' else ('full','common'))
            if mode == 'only':
                # Class-association probe with image embeddings. This is not
                # ground truth for whether the described trait is visible.
                for c in ids[active]:
                    others = ids[active & (ids != c)]
                    pos = scores[y == c, c]
                    neg = scores[(y != c) & active[y], c]
                    probes.append(dict(kind=key, name=names[c], own=pos.mean(),
                        others=neg.mean(), gap=pos.mean()-neg.mean(),
                        identical_descriptions=sum(descriptions[j]==descriptions[c] for j in others)))
            print(tag, 'common final %.2f' % sessions[-1]['tie_adjusted'], flush=True)
    summary = []
    for scope, method in dict.fromkeys((r['scope'],r['method']) for r in sessions):
        block = [r for r in sessions if r['scope']==scope and r['method']==method]
        summary.append(dict(block[-1], avg=np.mean([r['acc'] for r in block]),
                            avg_tie_adjusted=np.mean([r['tie_adjusted'] for r in block])))
    for name, data in [('summary',summary), ('sessions',sessions), ('prompts',audit),
                       ('confusions',pairs), ('complementarity',overlap), ('association',probes)]:
        if data:
            save_csv(out/(name+'.csv'), data)
    return sessions, audit


def run(dataset, args):
    import random
    import torch
    import torch.nn.functional as F
    from eval_clip_failure import config, features, DatasetManager, clip, load_clip_to_cpu, PROMPT
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cfg = config(dataset, args)
    dm = DatasetManager(cfg)
    names = [n.replace('_',' ').replace('-',' ') for n in dm.class_names]
    rows = (json.loads(Path(args.descriptions).read_text(encoding='utf8'))
            if args.descriptions else defaults(dataset))
    validate(rows, names)
    z = features(dm, cfg, args)
    if not np.array_equal(z['test_y'], dm.test_targets):
        raise ValueError('Test cache order mismatch')
    model = load_clip_to_cpu(cfg).float().eval().requires_grad_(False).to(args.device)

    @torch.inference_mode()
    def encode(prompts):
        tokens = clip.tokenize(prompts)
        return torch.cat([F.normalize(model.encode_text(t.to(args.device)).float(), dim=-1).cpu()
                          for t in tokens.split(args.batch)]).numpy()

    def length(prompt):
        return int(clip.tokenize([prompt]).argmax(1).item())+1

    if not np.allclose(encode([PROMPT.format(n) for n in names]), z['text'], atol=1e-4):
        raise ValueError('Cached baseline mismatch')
    out = Path(args.output)/dataset/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    dump(out/'metadata.json', dict(args=vars(args), dataset=dataset,
         source='external' if args.descriptions else 'manual pilot with shared group priors',
         baseline=PROMPT, sizes=list(map(len,dm.class_index_in_task))))
    print(dataset, out, flush=True)
    experiment(rows, dm.class_index_in_task, z['test'], z['test_y'], z['text'],
               encode, length, out, args)
    print('Completed', out, flush=True)


def self_test(args):
    from hashlib import sha256
    def encode(prompts):
        x = np.array([list(sha256(p.encode()).digest()) for p in prompts], dtype=float)-128
        return x/np.linalg.norm(x, axis=1, keepdims=True)

    def length(p):
        return len(re.findall(r'\w+|[^\w\s]', p))+2

    for ds in DATASETS:
        rows = defaults(ds)
        names = [r['name'] for r in rows]
        validate(rows, names)
        assert len(rows)==(200 if ds=='cub200' else 100)
        print(ds, 'common', sum(all(r[k] for k in KEYS) for r in rows))
        text = encode(names)
        sizes = [100]+[10]*10 if ds=='cub200' else [60]+[5]*8
        tasks = np.split(np.arange(len(rows)), np.cumsum(sizes)[:-1])
        for k in KEYS:
            mask = np.array([bool(r[k]) for r in rows])
            for src in donors(tasks, mask, text, args.seed):
                for task in tasks:
                    assert np.array_equal(np.sort(src[task]),task)
                    active = task[mask[task]]
                    if len(active)>1:
                        assert np.all(src[active]!=active)
        with tempfile.TemporaryDirectory() as tmp:
            sessions, audit = experiment(rows,tasks,text,np.arange(len(rows)),text,
                                         encode,length,Path(tmp),args)
            counts = {(r['class_id'],r['method']):r['tokens'] for r in audit}
            for (c,tag), n in counts.items():
                if tag.endswith('_neutral'):
                    assert counts[c,tag.replace('_neutral','_added')] == n
            for r in sessions:
                assert np.isclose(r['n']*r['delta_pp']/100, r['corrected']-r['damaged'])
                if r['method']=='classname':
                    assert r['acc']==100
    print('Self-test passed')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=(*DATASETS,'all'),default='all')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--backbone',default='ViT-B/16')
    p.add_argument('--cache-dir',default='output/clip_failure_cache')
    p.add_argument('--output',default='output/knowledge_e0_v2')
    p.add_argument('--data-root')
    p.add_argument('--descriptions')
    p.add_argument('--samples',action='store_true')
    p.add_argument('--rebuild-cache',action='store_true')
    p.add_argument('--self-test',action='store_true')
    for key, value in dict(seed=1, workers=4, batch=64, shuffles=3).items():
        p.add_argument('--'+key,type=int,default=value)
    args = p.parse_args()
    if min(args.batch,args.shuffles)<1 or min(args.seed,args.workers)<0:
        p.error('Invalid numeric argument')
    if args.self_test:
        self_test(args)
    else:
        if args.dataset=='all' and (args.data_root or args.descriptions):
            p.error('Use one dataset for custom inputs')
        for dataset in DATASETS if args.dataset=='all' else [args.dataset]:
            run(dataset,args)
