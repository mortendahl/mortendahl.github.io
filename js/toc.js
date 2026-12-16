// Highlight the current section in the post's sidebar table of contents.
// The TOC itself is rendered at build time (_includes/toc.html); this only
// adds the "active" marker, using the scrollspy that ships with Bootstrap.
$(function() {
    var $toc = $('#post-toc');
    if (!$toc.length) return;

    $('body').scrollspy({ target: '#post-toc', offset: 120 });

    // MathJax and images change the page height after load.
    $(window).on('load', function() { $('body').scrollspy('refresh'); });
});
