(function () {
  const USER = "Eryndov";
  const statusDot = document.getElementById("status-dot");
  const statusText = document.getElementById("status-text");
  const blitzEl = document.getElementById("rating-blitz");
  const rapidEl = document.getElementById("rating-rapid");
  const classicalEl = document.getElementById("rating-classical");
  const gamesEl = document.getElementById("games-count");

  function fmtRating(perf) {
    if (!perf || typeof perf.rating !== "number") return "—";
    return perf.prov ? perf.rating + "?" : String(perf.rating);
  }

  fetch("https://lichess.org/api/user/" + encodeURIComponent(USER))
    .then(function (res) {
      if (!res.ok) throw new Error("HTTP " + res.status);
      return res.json();
    })
    .then(function (data) {
      const perfs = data.perfs || {};
      blitzEl.textContent = fmtRating(perfs.blitz);
      rapidEl.textContent = fmtRating(perfs.rapid);
      classicalEl.textContent = fmtRating(perfs.classical);

      if (data.count && typeof data.count.all === "number") {
        gamesEl.textContent = data.count.all.toLocaleString();
      }

      if (data.online) {
        statusDot.classList.add("online");
        statusText.textContent = "Online";
      } else {
        statusText.textContent = "Offline";
      }
    })
    .catch(function () {
      statusText.textContent = "Lichess";
    });
})();
