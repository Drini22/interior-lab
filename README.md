# Interior Lab

Interior Lab infers what an exoplanet is made of from its measured mass, its radius and its host star, and shows the
interior profiles of the planets it finds: radius, pressure, density, temperature, gravity and the optical depth of the
envelope, from the centre to the transit radius.

**Open it: https://drini22.github.io/interior-lab/**

- Everything runs in your browser, in WebAssembly. No measurement and no result is sent to a server.
- The first visit downloads about 13 MB, mostly the tables of the interior model, when the first profiles are asked for.
- It is tested in Chrome on a desktop. Current Edge, Firefox and Safari should run it as well.

## What this repository holds

Only the built page, as it is served: the scripts, the two WebAssembly modules (the inference and the profile model) and
their data. The research code that trains and validates the models is not here.

## Credits

- The planet illustration is an artist's concept of 55 Cancri e by NASA, ESA, CSA and Ralf Crawford (STScI).
- The interior model reads tables built from published equations of state: water from AQUA (Haldemann et al. 2020),
  hydrogen and helium from Saumon, Chabrier & van Horn (1995), mantle minerals from the database of Stixrude &
  Lithgow-Bertelloni (2011), and the opacity fit of Freedman et al. (2014).
