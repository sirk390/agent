#

## Code Guidelines ##
- Don't write code comments. (Prefer a well named function call). If the datatype of function arguments are not obvious, a docstring is nice.
- Don't catch exceptions just to print or log a message. Let them bubble up.
- Avoid variables used only once.
- DRY
- Avoid functions starting with underscore: Any function should be re-usable.
- Don't test for None if the current code never passes None.
- Don't return None in case of errorneous input. Raise an exception
- Use early returns
- For list/dict parameters: use [] or {} as default (not None). We know the mutable default pitfall and avoid it by never modifying the parameter


  DRY (Don't Repeat Yourself)
  - Evite la duplication de code
  - Un seul endroit à modifier lors des changements
  - Réduit les bugs de maintenance

  Eviter les fonctions avec underscore
  - Encourage la réutilisabilité
  - Evite le code "jetable"
  - Force à penser l'architecture globalement
  - Les fonctions privées (_func) sont souvent un anti-pattern

  Ne pas tester None inutilement
  - Evite les vérifications défensives excessives
  - Réduit la complexité du code
  - Fait confiance aux types et au contrat de code

  Paramètres liste/dict : utiliser [] ou {} directement
  - Contrairement à la recommandation courante pour débutants, on préfère la lisibilité
  - On connaît très bien le piège des mutables par défaut et on sait l'éviter
  - Règle simple : ne JAMAIS modifier le paramêtre (pas de .append(), .extend(), etc.)
  - Si modification nécessaire, créer une nouvelle liste : items = list(items) ou items = items + [x]
  - Code plus lisible : def func(items=[]) au lieu de def func(items=None) + if items is None: items = []
  - On est experts, on maîtrise ce pattern

  JavaScript : utiliser async/await au lieu de .then()/.catch()
  - Plus lisible et plus facile à débugger
  - Les exceptions non catchées apparaissent automatiquement dans la console
  - Pas besoin de .catch() juste pour logger (même règle que Python)
  - Code séquentiel plus naturel à lire
  - Exemple : async function foo() { const data = await fetch(...); } au lieu de fetch(...).then(...).catch(...)

  Ces règles visent un code plus maintenable, lisible et robuste.

## Commits ##

- Messages de 1 ligne par changement, pas de titre global
- En cas de plusieurs features/fixs commités ensemble, mettre des tirets
- Tojours commencer pas "Fix" si c'est un fix. Pour les autres type rien d'obligatoire
- Pas de "Co-Authored-By:"

## Tests ##
- Nommage Roy Osherove : test_UnitOfWork_StateUnderTest_ExpectedBehavior (ex: test_Facture_WhenAlreadyExists_DoesNotDuplicate)
- Structure Arrange-Act-Assert avec une ligne vide entre chaque section