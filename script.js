
// HIJABVISION AI - SCANNING EFFECT

(function () {
    const scanner = document.querySelector(".scanner-line");

    if (!scanner) return;

    scanner.animate(
        [
            { transform: "translateY(0)" },
            { transform: "translateY(180px)" },
            { transform: "translateY(0)" }
        ],
        {
            duration: 1800,
            iterations: Infinity,
            easing: "ease-in-out"
        }
    );
})();
