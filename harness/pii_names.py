"""Nomi e cognomi italiani tra i più diffusi (R4, KDD-8): elenco chiuso scritto a mano.

Serve a riconoscere una colonna di nomi di persona anche quando il nome della colonna non lo dice
(`medico_curante`). Copertura limitata per scelta: niente download né licenze, e una colonna conta
solo se metà delle righe ha un nome **e** un cognome dell'elenco (`pii._full_name`).
Forma: minuscole, senza accenti né apostrofi (`D'Angelo` -> `dangelo`, `De Luca` -> `deluca`).
"""

FIRST_NAMES = frozenset(
    """
adriana agnese alberto alessandra alessandro alessia alice amedeo andrea angela angelo anna
annalisa antonella antonio arianna armando arturo aurora barbara beatrice benedetta bruno camilla
carla carlo carmela carmen caterina cesare chiara claudia claudio cristian cristina daniela daniele
dario davide debora diego domenico donatella edoardo elena elisa elisabetta emanuela emanuele
emma enrico enzo ettore fabio fabrizio federica federico filippo francesca francesco franco
gabriele gabriella giacomo gianluca gianni giorgia giorgio giovanna giovanni giulia giuliana
giulio giuseppe giuseppina gloria grazia greta ilaria irene lorenzo laura leonardo letizia
lisa luca lucia luciano luigi luisa manuela marcello marco margherita maria marianna marina
mario marisa marta martina massimo matilde matteo maurizio michela michele mirko monica nadia
nicola nicolo noemi ornella paola paolo pasquale patrizia piero pietro raffaele raffaella
renato riccardo rita roberta roberto rocco rosa rosanna rossella salvatore samuele sandra
sara serena sergio silvia simona simone sofia stefania stefano teresa tiziana tommaso umberto
valentina valeria valerio vincenzo viola vittoria vittorio walter
""".split()
)

LAST_NAMES = frozenset(
    """
amato barbieri barone basile bassi battaglia bellini benedetti bernardi bertolini bianchi
bianco bonetti bruno caputo carbone caruso cattaneo colombo conte conti coppola costa cristiani
damico dangelo deangelis defilippis dellatorre deluca demarco derosa desantis esposito fabbri
farina ferrara ferrari ferraro ferri fiore fontana franco galli gallo gatti gentile giordano
giuliani grassi greco guerra guidi leone lombardi lombardo longo mancini marchetti marchi
mariani marini marino martinelli martini mazza messina meloni monti morelli moretti negri neri
orlando pace palumbo parisi pellegrini pellegrino piras pozzi rinaldi ricci rizzi rizzo romano
romeo rossetti rossi russo sala sanna santoro sartori serra silvestri sorrentino testa valentini
verdi villa vitale
""".split()
)
